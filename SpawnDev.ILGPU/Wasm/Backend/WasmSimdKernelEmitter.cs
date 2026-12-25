// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.Wasm
//                    WebAssembly Compute Backend for Blazor WebAssembly
//
// File: WasmSimdKernelEmitter.cs
//
// Wasm SIMD128 port — Stage 3a increment 2: the ADDITIVE v128 `kernel_simd` emitter.
// See Plans/wasm-simd128-phase3-velocity-port-design-2026-06-14.md.
//
// Architecture (LOCKED, zero scalar-path risk):
//   - The scalar `kernel` is generated exactly as before and stays BYTE-IDENTICAL — this file
//     never modifies the scalar GenerateCode(*) methods; it only CALLS them in a fresh, isolated
//     local/Code context for the lane-uniform (address / invariant / terminator) values, and emits
//     v128 ONLY for the lane-VARIANT primitive DATA values (load result, f32x4 arithmetic, store).
//   - Selected by ONE guard (WasmBackend): emit `kernel_simd` additionally iff
//     `EffectiveWasmSimd && WasmSimdAnalysis.Vectorizable && TryGenerateSimdKernel(...)`.
//   - `kernel_simd` processes 4 consecutive lanes/call; the worker loop runs it for full groups
//     and the EXISTING scalar `kernel` handles the `count % 4` tail (no masks — Stage 3b).
//   - HARD BAIL: any value/shape outside the Stage-3a f32 unit-stride elementwise class makes this
//     return false ⇒ no `kernel_simd` is emitted ⇒ pure scalar path ⇒ nothing regresses, the kernel
//     just doesn't speed up yet. Coverage grows in later increments (i64/f64 2-lane, gather, masks).
//
// Routing per value (single-block, no-barrier; the analysis already excluded barriers/atomics/
// warp ops / lane-variant branches):
//   - result type is a pointer (AddressSpaceType)            -> SCALAR (the lane-BASE address;
//     reuses the proven scalar LEA/view emission). v128.load/store reads/writes 4 contiguous lanes
//     from that base (unit-stride assumption — verified numerically by the CPU-oracle gate).
//   - lane-INVARIANT primitive value                          -> SCALAR (splatted to v128 only where
//     it feeds a vector op).
//   - lane-VARIANT primitive f32 value (Load / f32x4 arith)   -> v128 local.
//   - Store of a lane-variant value to a unit-stride address  -> v128.store.
// ---------------------------------------------------------------------------------------

using System.Collections.Generic;
using System.Linq;
using global::ILGPU.IR;
using global::ILGPU.IR.Analyses;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;

namespace SpawnDev.ILGPU.Wasm.Backend
{
    public partial class WasmKernelFunctionGenerator
    {
        /// <summary>The emitted v128 `kernel_simd` body (4 lanes/call), or null if not emitted.</summary>
        internal byte[]? SimdKernelCode;
        /// <summary>The locals declared by the v128 `kernel_simd` body (parallel to <see cref="SimdKernelCode"/>).</summary>
        internal List<WasmLocal>? SimdKernelLocals;
        /// <summary>True iff a valid `kernel_simd` was emitted (⇒ dispatch may run it by-4 + scalar tail).</summary>
        internal bool HasSimdKernel;

        /// <summary>Count of lane-variant v128 STORES emitted in the current SIMD pass. MUST be &gt; 0 for a
        /// valid `kernel_simd`: the by-4 dispatch runs `kernel_simd(i)` once per 4 threads, so if the body
        /// has NO per-lane v128 store it would process only lane i and SKIP i+1..i+3. A kernel the analysis
        /// classified as all-lane-uniform produces zero v128 stores → it must bail to the scalar path
        /// (which runs every thread). Guards against any analysis under-detection of lane variance.</summary>
        private int _simdV128StoreCount;

        /// <summary>The lane-VARIANT values that were actually emitted as a real v128 local (a Load
        /// result or an f32x4/i32x4 arithmetic result). A lane-variant operand that is NOT in this set
        /// is something the 4-lane model cannot broadcast correctly — most importantly the per-lane
        /// thread INDEX used as DATA (e.g. <c>out[i] = i * 2</c>): it differs per lane as
        /// <c>(base, base+1, base+2, base+3)</c>, NOT a splat of <c>base</c>. <see cref="PushAsV128"/>
        /// bails when it sees such an operand, so index-as-data kernels fall back to scalar until the
        /// index-vector increment lands. Reset per <see cref="TryGenerateSimdKernel"/> attempt.</summary>
        private readonly HashSet<Value> _simdV128Values = new();

        /// <summary>For 2-lane (f64x2) DOUBLE-PUMPED values: the SECOND v128 local (lanes 2,3). The main
        /// local (lanes 0,1) is the usual one in <see cref="_simdV128Values"/>. The by-4 dispatch processes
        /// 4 thread-ids; an f64 value spans them as two f64x2 v128s, so every f64 op runs twice (lo + hi).
        /// Restricted to the single-block path (the loop/diamond paths BAIL on any 2-lane value — their phi
        /// model is one local per value). Reset per attempt.</summary>
        private readonly Dictionary<Value, uint> _simdHiLocal = new();

        /// <summary>
        /// Attempts to emit the additive v128 <c>kernel_simd</c> for the Stage-3a f32 unit-stride
        /// elementwise class. Saves/clears/restores the generator's local+Code context so the
        /// already-generated scalar <c>kernel</c> is left byte-identical. Returns false (and emits
        /// nothing) on any shape outside the class — the caller then ships scalar-only.
        /// MUST be called AFTER the scalar <see cref="GenerateCode()"/> has produced the scalar Code.
        /// </summary>
        internal bool TryGenerateSimdKernel()
        {
            HasSimdKernel = false;
            SimdKernelCode = null;
            SimdKernelLocals = null;

            if (_indexParam == null)
                return false;
            if (_phiViewLengths.Count > 0)
                return false;   // the emitters below write a view phi's pointer, not its length local
            if (_blockCount != 1)
                // multi-block: counted loop (single-block body), DIVERGENT loop (multi-block diamond body),
                // single if-diamond, conditional (masked) store, else a general ACYCLIC pure select region.
                // Each bails to the proven scalar path on anything outside its exact shape.
                return TryGenerateSimdLoopKernel() || TryGenerateSimdDivergentLoopKernel()
                    || TryGenerateSimdDiamondKernel() || TryGenerateSimdMaskedStoreKernel()
                    || TryGenerateSimdAcyclicKernel();

            var analysis = WasmSimdAnalysis.Analyze(Method, _indexParam, out var laneVariant);
            if (!analysis.Vectorizable)
                return false;

            var block = Method.Blocks.First();

            // First-cut class gate: every value must be emittable as f32 4-lane (or a scalar
            // address/invariant/terminator). Bail BEFORE mutating any state if not.
            foreach (var v in block)
                if (!IsStage3aEmittable(v, laneVariant))
                    return false;

            // ── Save the scalar context (readonly fields → clear+restore CONTENTS) ──
            var savedCode = Code.ToArray();
            var savedLocals = new List<WasmLocal>(_locals);
            var savedMap = new Dictionary<string, uint>(_localMap);
            var savedNext = _nextLocalIndex;
            var savedFirstState = new Dictionary<uint, int>(_localFirstState);
            var savedCrosses = new HashSet<uint>(_localCrossesState);

            bool ok = false;
            try
            {
                // Fresh body context: keep ONLY the parameter local mappings (index < _paramCount);
                // body locals start empty, next local index resumes after the params.
                Code.Clear();
                _locals.Clear();
                var paramMap = savedMap.Where(kv => kv.Value < _paramCount)
                                       .ToDictionary(kv => kv.Key, kv => kv.Value);
                _localMap.Clear();
                foreach (var kv in paramMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = (uint)_paramCount;
                _localFirstState.Clear();
                _localCrossesState.Clear();
                _simdV128StoreCount = 0;
                _simdV128Values.Clear();
                _simdHiLocal.Clear();

                foreach (var v in block)
                {
                    if (!EmitSimdValue(v, laneVariant))
                        return false; // (finally restores; ok stays false)
                }

                // SAFETY: a valid kernel_simd MUST contain at least one lane-variant v128 store. If the
                // analysis under-detected variance (e.g. a thread-position intrinsic it failed to seed),
                // every value would be emitted scalar and kernel_simd would have NO v128 store — then the
                // by-4 dispatch (kernel_simd(i), i+=4) would process only lane i and silently skip
                // i+1..i+3. Bail to the always-correct scalar path instead.
                if (_simdV128StoreCount == 0)
                    return false; // (finally restores)

                if (block.Terminator != null)
                    GenerateCodeFor(block.Terminator); // ReturnTerminator — lane-uniform
                WasmModuleBuilder.EmitI32Const(Code, 0); // i32 return (0 = done), matches scalar

                SimdKernelCode = Code.ToArray();
                SimdKernelLocals = new List<WasmLocal>(_locals);
                HasSimdKernel = true;
                ok = true;
                return true;
            }
            finally
            {
                // Restore the scalar context exactly (so WasmBackend reads the unchanged scalar Code).
                Code.Clear(); Code.AddRange(savedCode);
                _locals.Clear(); _locals.AddRange(savedLocals);
                _localMap.Clear(); foreach (var kv in savedMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = savedNext;
                _localFirstState.Clear(); foreach (var kv in savedFirstState) _localFirstState[kv.Key] = kv.Value;
                _localCrossesState.Clear(); foreach (var x in savedCrosses) _localCrossesState.Add(x);
                if (!ok) { HasSimdKernel = false; SimdKernelCode = null; SimdKernelLocals = null; }
            }
        }

        /// <summary>
        /// Stage-3a MULTI-BLOCK path: vectorizes the CANONICAL counted while-loop shape
        /// (entry → header[cond] → body → header back-edge, exit after) — e.g. an un-unrolled
        /// <c>for(k=0;k&lt;reps;k++) acc = f(acc, a[i]…)</c>. Control flow is lane-UNIFORM (the
        /// induction variable + bound + condition are all lane-invariant → emitted SCALAR), so the
        /// loop structure is identical across the 4 lanes; only the lane-VARIANT data (loads,
        /// arithmetic, the accumulator phi) becomes v128. Emitted as structured wasm
        /// <c>block $exit { loop $hdr { &lt;cond→br_if exit&gt; &lt;body v128&gt; &lt;phi updates&gt; br $hdr } }</c>.
        /// Detection uses ILGPU's <see cref="LoopInfo{TOrder,TDirection}"/> (single entry/header/exit/
        /// back-edge); ANYTHING outside this exact shape returns false ⇒ the proven scalar state-machine
        /// path runs (zero regression). Saves/restores the generator context like the single-block path,
        /// so the scalar kernel stays byte-identical.
        /// </summary>
        private bool TryGenerateSimdLoopKernel()
        {
            // ── Detect the canonical single counted while-loop (var avoids naming LoopInfo<,>) ──
            if (_blockCount != 4) return false;          // entry, header, body, exit
            var cfg = Method.Blocks.CreateCFG();
            var loops = cfg.CreateLoops();
            if (loops.Count != 1) return false;          // exactly one loop ⇒ not nested
            BasicBlock? entryB = null, headerB = null, bodyB = null, exitB = null, backEdgeB = null;
            bool isDoWhile = true, gotInfo = false;
            foreach (var loop in loops)
            {
                if (!loop.TryGetLoopInfo(out var info) || info == null) return false;
                entryB = info.Entry; headerB = info.Header; bodyB = info.Body; exitB = info.Exit;
                backEdgeB = info.BackEdge; isDoWhile = info.IsDoWhileLoop; gotInfo = true;
            }
            if (!gotInfo || isDoWhile) return false;     // while-loop only (top-tested); do-while later
            if (entryB == null || headerB == null || bodyB == null || exitB == null) return false;

            BasicBlock entry = entryB, header = headerB, body = bodyB, exit = exitB;
            if (!ReferenceEquals(backEdgeB, body)) return false;         // single body block is the back-edge
            // Terminator shapes: entry/body → unconditional to header; header → IfBranch; exit → return.
            if (entry.Terminator is not UnconditionalBranch eub || !ReferenceEquals(eub.Target, header)) return false;
            if (body.Terminator is not UnconditionalBranch bub || !ReferenceEquals(bub.Target, header)) return false;
            if (header.Terminator is not IfBranch hib) return false;
            if (exit.Terminator is not ReturnTerminator) return false;
            // The IfBranch must go header→{body, exit} in some order.
            bool condTrueIsBody = ReferenceEquals(hib.TrueTarget, body) && ReferenceEquals(hib.FalseTarget, exit);
            bool condTrueIsExit = ReferenceEquals(hib.TrueTarget, exit) && ReferenceEquals(hib.FalseTarget, body);
            if (!condTrueIsBody && !condTrueIsExit) return false;

            var analysis = WasmSimdAnalysis.Analyze(Method, _indexParam, out var laneVariant);
            if (!analysis.Vectorizable) return false;

            // Collect header phis; classify each (variant→v128, invariant→scalar). Each must have
            // exactly the two predecessors {entry, body}. A variant phi must be a 4-lane class (f32/i32).
            var headerPhis = new List<PhiValue>();
            foreach (var ve in header)
                if (ve.Value is PhiValue phi)
                {
                    if (phi.Count != 2) return false;
                    bool hasEntry = false, hasBody = false;
                    for (int j = 0; j < phi.Count; j++)
                    {
                        if (ReferenceEquals(phi.Sources[j], entry)) hasEntry = true;
                        else if (ReferenceEquals(phi.Sources[j], body)) hasBody = true;
                    }
                    if (!hasEntry || !hasBody) return false;
                    if (laneVariant.Contains(phi) && ClassOf(phi.Type) == LaneClass.None) return false; // unclassifiable phi
                    headerPhis.Add(phi);
                }

            // Class-gate every non-phi value in every block (phis handled above; terminators handled
            // structurally). A lane-variant CompareValue would be a data compare (selects) → out of class.
            // (2-lane f64/i64 values ARE allowed here — the loop path double-pumps them, incl. the phi.)
            foreach (var b in new[] { entry, header, body, exit })
                foreach (var ve in b)
                {
                    var v = ve.Value;
                    if (v is PhiValue) continue;
                    if (!IsStage3aEmittable(v, laneVariant)) return false;
                }

            // ── Save the scalar context (mirror the single-block path) ──
            var savedCode = Code.ToArray();
            var savedLocals = new List<WasmLocal>(_locals);
            var savedMap = new Dictionary<string, uint>(_localMap);
            var savedNext = _nextLocalIndex;
            var savedFirstState = new Dictionary<uint, int>(_localFirstState);
            var savedCrosses = new HashSet<uint>(_localCrossesState);
            bool savedStateMachine = _isStateMachine;

            bool ok = false;
            try
            {
                Code.Clear();
                _locals.Clear();
                var paramMap = savedMap.Where(kv => kv.Value < _paramCount).ToDictionary(kv => kv.Key, kv => kv.Value);
                _localMap.Clear();
                foreach (var kv in paramMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = (uint)_paramCount;
                _localFirstState.Clear();
                _localCrossesState.Clear();
                _simdV128StoreCount = 0;
                _simdV128Values.Clear();
                _simdHiLocal.Clear();
                _isStateMachine = false; // straight-line value emission within blocks

                // Pre-allocate header phi locals (v128 for lane-variant, scalar otherwise; 2-lane f64/i64
                // phis get a SECOND v128 for the hi half so the accumulator double-pumps like any 2-lane value).
                foreach (var phi in headerPhis)
                {
                    if (laneVariant.Contains(phi))
                    {
                        AllocateLocal(phi, WasmOpCodes.V128);
                        _simdV128Values.Add(phi);
                        if (Is2Lane(ClassOf(phi.Type)))
                            _simdHiLocal[phi] = AllocateNewLocal(WasmOpCodes.V128);
                    }
                    else
                    {
                        AllocateLocal(phi, GetWasmType(phi));
                    }
                }

                // entry block values, then init the header phis from the entry predecessor.
                foreach (var ve in entry) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                if (!WriteHeaderPhis(headerPhis, entry, laneVariant)) return false;

                // block $exit { loop $hdr {   (void block types, like the scalar state machine)
                Code.Add(WasmOpCodes.Block); Code.Add(WasmOpCodes.Void);
                Code.Add(WasmOpCodes.Loop); Code.Add(WasmOpCodes.Void);

                // header non-phi values (the loop condition compare etc.)
                foreach (var ve in header) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                // conditional exit: continue into body while staying in the loop; br_if 1 ($exit) to leave.
                EmitGetLocal(hib.Condition.Resolve());
                if (condTrueIsBody) Code.Add(WasmOpCodes.I32Eqz); // exit when !(cond)
                Code.Add(WasmOpCodes.BrIf); WasmModuleBuilder.EmitU32Leb128(Code, 1); // → $exit

                // body values, then update the header phis from the body (back-edge) predecessor.
                foreach (var ve in body) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                if (!WriteHeaderPhis(headerPhis, body, laneVariant)) return false;

                Code.Add(WasmOpCodes.Br); WasmModuleBuilder.EmitU32Leb128(Code, 0); // br $hdr
                Code.Add(WasmOpCodes.End); // end loop
                Code.Add(WasmOpCodes.End); // end block

                // exit block values + return 0 (matches scalar).
                foreach (var ve in exit) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                if (_simdV128StoreCount == 0) return false; // must do real per-lane vector work (the o[i] store)
                if (exit.Terminator != null) GenerateCodeFor(exit.Terminator);
                WasmModuleBuilder.EmitI32Const(Code, 0);

                SimdKernelCode = Code.ToArray();
                SimdKernelLocals = new List<WasmLocal>(_locals);
                HasSimdKernel = true;
                ok = true;
                return true;
            }
            finally
            {
                Code.Clear(); Code.AddRange(savedCode);
                _locals.Clear(); _locals.AddRange(savedLocals);
                _localMap.Clear(); foreach (var kv in savedMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = savedNext;
                _localFirstState.Clear(); foreach (var kv in savedFirstState) _localFirstState[kv.Key] = kv.Value;
                _localCrossesState.Clear(); foreach (var x in savedCrosses) _localCrossesState.Add(x);
                _isStateMachine = savedStateMachine;
                if (!ok) { HasSimdKernel = false; SimdKernelCode = null; SimdKernelLocals = null; }
            }
        }

        /// <summary>
        /// DIVERGENT loop (Stage-3b + loops): a counted while-loop whose BODY is a multi-block acyclic
        /// diamond region (a data-dependent select inside the loop that ILGPU did NOT if-convert), e.g.
        /// `for(k&lt;reps) acc += a[i]&gt;0 ? a[i] : b[i]`. The single-block loop path (TryGenerateSimdLoopKernel)
        /// bails (its body must be one block). This combines the loop structure (header phis + structured
        /// wasm loop) with the acyclic IF-CONVERTER for the body region: emit the body blocks speculatively
        /// in topo order, resolve in-body phis via a bitselect tree (control paths STOP at the header so the
        /// uniform loop condition isn't a per-lane mask), then update the header phis from the back-edge.
        /// while-loop only, no nested loops, body pure (no stores/atomics/barriers/calls/gather/div), no
        /// per-lane break (no body edge to the exit). Anything else ⇒ scalar.
        /// </summary>
        private bool TryGenerateSimdDivergentLoopKernel()
        {
            var cfg = Method.Blocks.CreateCFG();
            var loops = cfg.CreateLoops();
            if (loops.Count != 1) return false;                  // exactly one loop (no nested loops)
            BasicBlock entry = null, header = null, bodyEntry = null, exit = null, backEdge = null;
            bool isDoWhile = false, got = false;
            foreach (var loop in loops)
            {
                if (!loop.TryGetLoopInfo(out var info) || info == null) return false;
                entry = info.Entry; header = info.Header; bodyEntry = info.Body; exit = info.Exit;
                backEdge = info.BackEdge; isDoWhile = info.IsDoWhileLoop; got = true;
            }
            if (!got || isDoWhile) return false;
            if (entry == null || header == null || bodyEntry == null || exit == null || backEdge == null) return false;
            if (ReferenceEquals(backEdge, bodyEntry)) return false; // single-block body ⇒ TryGenerateSimdLoopKernel's job
            if (entry.Terminator is not UnconditionalBranch eub || !ReferenceEquals(eub.Target, header)) return false;
            if (backEdge.Terminator is not UnconditionalBranch beub || !ReferenceEquals(beub.Target, header)) return false;
            if (header.Terminator is not IfBranch hib) return false;
            if (exit.Terminator is not ReturnTerminator) return false;
            bool condTrueIsBody = ReferenceEquals(hib.TrueTarget, bodyEntry) && ReferenceEquals(hib.FalseTarget, exit);
            bool condTrueIsExit = ReferenceEquals(hib.TrueTarget, exit) && ReferenceEquals(hib.FalseTarget, bodyEntry);
            if (!condTrueIsBody && !condTrueIsExit) return false;

            var analysis = WasmSimdAnalysis.Analyze(Method, _indexParam, out var laneVariant);
            if (laneVariant.Count == 0) return false;

            // Body region = the loop's blocks except the header (everything but entry/header/exit).
            var bodyRegion = new List<BasicBlock>();
            foreach (var b in Method.Blocks)
                if (!ReferenceEquals(b, entry) && !ReferenceEquals(b, header) && !ReferenceEquals(b, exit))
                    bodyRegion.Add(b);
            if (bodyRegion.Count == 0) return false;
            var bodySet = new HashSet<BasicBlock>(bodyRegion);

            // Header phis: exactly preds {entry, backEdge}; variant→v128 accumulator, invariant→scalar induction.
            var headerPhis = new List<PhiValue>();
            foreach (var ve in header)
                if (ve.Value is PhiValue phi)
                {
                    if (phi.Count != 2) return false;
                    bool hasEntry = false, hasBack = false;
                    for (int j = 0; j < phi.Count; j++)
                    {
                        if (ReferenceEquals(phi.Sources[j], entry)) hasEntry = true;
                        else if (ReferenceEquals(phi.Sources[j], backEdge)) hasBack = true;
                    }
                    if (!hasEntry || !hasBack) return false;
                    if (laneVariant.Contains(phi) && ClassOf(phi.Type) == LaneClass.None) return false;
                    headerPhis.Add(phi);
                }

            // Validate body region (pure, no break, in-body phis resolvable) + plan the in-body selects.
            var plans = new Dictionary<PhiValue, List<(Value val, List<(CompareValue cond, bool edge)> path)>>();
            foreach (var b in bodyRegion)
            {
                // successors must stay inside the body, except the back-edge → header (no per-lane break to exit).
                if (b.Terminator is IfBranch bib)
                {
                    if (!bodySet.Contains(bib.TrueTarget) || !bodySet.Contains(bib.FalseTarget)) return false;
                }
                else if (b.Terminator is UnconditionalBranch bub2)
                {
                    if (!(bodySet.Contains(bub2.Target) || (ReferenceEquals(b, backEdge) && ReferenceEquals(bub2.Target, header)))) return false;
                }
                else return false;
                foreach (var ve in b)
                {
                    var v = ve.Value;
                    if (v is PhiValue phi)
                    {
                        var plan = ResolvePhiTree(phi, laneVariant, header); // control paths stop at the header
                        if (plan == null) return false;
                        plans[phi] = plan;
                        continue;
                    }
                    if (v is Store) return false;                  // a store inside the loop body is conditional ⇒ later
                    if (v is GenericAtomic or AtomicCAS or global::ILGPU.IR.Values.Barrier or MemoryBarrier or PredicateBarrier or MethodCall or Alloca) return false;
                    if (v is Load gl && gl.Source.Resolve() is LoadElementAddress gle && IsGatherLEA(gle)) return false;
                    if (v is BinaryArithmeticValue dv && (dv.Kind == BinaryArithmeticKind.Div || dv.Kind == BinaryArithmeticKind.Rem)) return false;
                    if (v.Type is AddressSpaceType) continue;
                    if (!laneVariant.Contains(v)) continue;
                    if (!IsStage3aEmittable(v, laneVariant)) return false;
                }
            }
            // entry + header + exit non-phi values must also be emittable.
            foreach (var b in new[] { entry, header, exit })
                foreach (var ve in b)
                {
                    var v = ve.Value;
                    if (v is PhiValue) continue;
                    if (!IsStage3aEmittable(v, laneVariant)) return false;
                }

            // ── save context ──
            var savedCode = Code.ToArray();
            var savedLocals = new List<WasmLocal>(_locals);
            var savedMap = new Dictionary<string, uint>(_localMap);
            var savedNext = _nextLocalIndex;
            var savedFirstState = new Dictionary<uint, int>(_localFirstState);
            var savedCrosses = new HashSet<uint>(_localCrossesState);
            bool savedStateMachine = _isStateMachine;
            bool ok = false;
            try
            {
                Code.Clear(); _locals.Clear();
                var paramMap = savedMap.Where(kv => kv.Value < _paramCount).ToDictionary(kv => kv.Key, kv => kv.Value);
                _localMap.Clear(); foreach (var kv in paramMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = (uint)_paramCount;
                _localFirstState.Clear(); _localCrossesState.Clear();
                _simdV128StoreCount = 0; _simdV128Values.Clear(); _simdHiLocal.Clear();
                _isStateMachine = false;

                foreach (var phi in headerPhis)
                {
                    if (laneVariant.Contains(phi))
                    {
                        AllocateLocal(phi, WasmOpCodes.V128); _simdV128Values.Add(phi);
                        if (Is2Lane(ClassOf(phi.Type))) _simdHiLocal[phi] = AllocateNewLocal(WasmOpCodes.V128);
                    }
                    else AllocateLocal(phi, GetWasmType(phi));
                }

                foreach (var ve in entry) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                if (!WriteHeaderPhis(headerPhis, entry, laneVariant)) return false;

                Code.Add(WasmOpCodes.Block); Code.Add(WasmOpCodes.Void);
                Code.Add(WasmOpCodes.Loop); Code.Add(WasmOpCodes.Void);

                foreach (var ve in header) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                EmitGetLocal(hib.Condition.Resolve());
                if (condTrueIsBody) Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.BrIf); WasmModuleBuilder.EmitU32Leb128(Code, 1); // → $exit

                // body region: topo (block) order — resolve in-body phis (bitselect tree) then pure values.
                foreach (var b in bodyRegion)
                {
                    foreach (var ve in b)
                        if (ve.Value is PhiValue phi)
                            if (!EmitPhiTree(phi, plans[phi], laneVariant)) return false;
                    foreach (var ve in b)
                    {
                        var v = ve.Value;
                        if (v is PhiValue) continue;
                        if (!EmitSimdValue(v, laneVariant)) return false;
                    }
                }
                if (!WriteHeaderPhis(headerPhis, backEdge, laneVariant)) return false;

                Code.Add(WasmOpCodes.Br); WasmModuleBuilder.EmitU32Leb128(Code, 0); // br $hdr
                Code.Add(WasmOpCodes.End); Code.Add(WasmOpCodes.End);

                foreach (var ve in exit) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                if (_simdV128StoreCount == 0) return false;
                if (exit.Terminator != null) GenerateCodeFor(exit.Terminator);
                WasmModuleBuilder.EmitI32Const(Code, 0);

                SimdKernelCode = Code.ToArray();
                SimdKernelLocals = new List<WasmLocal>(_locals);
                HasSimdKernel = true; ok = true;
                return true;
            }
            finally
            {
                Code.Clear(); Code.AddRange(savedCode);
                _locals.Clear(); _locals.AddRange(savedLocals);
                _localMap.Clear(); foreach (var kv in savedMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = savedNext;
                _localFirstState.Clear(); foreach (var kv in savedFirstState) _localFirstState[kv.Key] = kv.Value;
                _localCrossesState.Clear(); foreach (var x in savedCrosses) _localCrossesState.Add(x);
                _isStateMachine = savedStateMachine;
                if (!ok) { HasSimdKernel = false; SimdKernelCode = null; SimdKernelLocals = null; }
            }
        }

        /// <summary>Writes each header phi's local from the operand contributed by <paramref name="pred"/>
        /// (entry = the loop-entry init; body = the back-edge update). Lane-variant phis are written as a
        /// v128 (the source v128 local, or a splat of a uniform init); lane-invariant (induction) phis are
        /// written scalar with i32/i64 width coercion, mirroring the scalar <c>PushPhiValues</c>.</summary>
        private bool WriteHeaderPhis(List<PhiValue> headerPhis, BasicBlock pred, HashSet<Value> laneVariant)
        {
            // The header phis of one edge are a PARALLEL copy: every source is pushed onto the
            // operand stack BEFORE any phi local is written, then the locals are set in reverse
            // push order. Setting each phi as soon as its source was pushed let a later phi read
            // an already-updated one (a loop rotating its values: a' = b, b' = a).
            var setOrder = new List<uint>();
            foreach (var phi in headerPhis)
            {
                int j = -1;
                for (int s = 0; s < phi.Count; s++) if (ReferenceEquals(phi.Sources[s], pred)) { j = s; break; }
                if (j < 0) return false;
                var src = phi[j].Resolve();
                var phiLocal = GetLocal(phi);
                if (laneVariant.Contains(phi) && Is2Lane(ClassOf(phi.Type)))
                {
                    // 2-lane (f64/i64) accumulator: write BOTH halves (lo + hi).
                    if (!_simdHiLocal.TryGetValue(phi, out var phiHi)) return false;
                    if (!Push2Lane(src, false, laneVariant)) return false;
                    setOrder.Add(phiLocal);
                    if (!Push2Lane(src, true, laneVariant)) return false;
                    setOrder.Add(phiHi);
                    continue;
                }
                if (laneVariant.Contains(phi))
                {
                    if (!PushAsV128(src, laneVariant)) return false; // v128 source, or splat of a uniform init
                }
                else
                {
                    EmitGetLocal(src);
                    var srcType = GetWasmTypeFromIR(src.Type);
                    var phiType = GetLocalType(phiLocal);
                    if (srcType == WasmOpCodes.I64 && phiType == WasmOpCodes.I32) Code.Add(WasmOpCodes.I32WrapI64);
                    else if (srcType == WasmOpCodes.I32 && phiType == WasmOpCodes.I64) Code.Add(WasmOpCodes.I64ExtendI32S);
                }
                setOrder.Add(phiLocal);
            }
            for (int i = setOrder.Count - 1; i >= 0; i--)
                WasmModuleBuilder.EmitLocalSet(Code, setOrder[i]);
            return true;
        }

        /// <summary>
        /// Stage-3b (lite) MULTI-BLOCK path: vectorizes a divergent if-DIAMOND
        /// (entry[cond] → then → merge, entry → else → merge) — the shape a data-dependent ternary
        /// <c>o[i] = cond ? x : y</c> lowers to — via MASK-based IF-CONVERSION: compute the per-lane
        /// compare MASK, execute BOTH sides unconditionally (legal only because they are side-effect-free
        /// — pure loads + arithmetic; the single store lives in the merge block), then merge each result
        /// phi with <c>v128.bitselect(trueSideVal, falseSideVal, mask)</c>. No real per-lane branching.
        /// Detection: 4 acyclic blocks, entry IfBranch on a lane-variant comparison, then/else each
        /// unconditionally branch to the one merge block, merge returns. ANYTHING else ⇒ scalar fallback.
        /// Same context save/restore as the other SIMD paths (scalar kernel stays byte-identical).
        /// </summary>
        private bool TryGenerateSimdDiamondKernel()
        {
            if (_blockCount != 4) return false;
            var cfg = Method.Blocks.CreateCFG();
            if (cfg.CreateLoops().Count != 0) return false;   // acyclic diamond only (no loops)

            // entry = the block whose terminator is an IfBranch; it must be the method's first block.
            BasicBlock? entryB = null;
            foreach (var b in Method.Blocks) { if (b.Terminator is IfBranch) { entryB = b; break; } }
            if (entryB == null || !ReferenceEquals(entryB, Method.Blocks.First())) return false;
            var entry = entryB;
            var ifb = (IfBranch)entry.Terminator;
            var tTarget = ifb.TrueTarget; var fTarget = ifb.FalseTarget;
            if (ReferenceEquals(tTarget, fTarget)) return false;
            // then/else each unconditionally branch to the SAME merge block.
            if (tTarget.Terminator is not UnconditionalBranch tub) return false;
            if (fTarget.Terminator is not UnconditionalBranch fub) return false;
            if (!ReferenceEquals(tub.Target, fub.Target)) return false;
            var merge = tub.Target;
            if (merge.Terminator is not ReturnTerminator) return false;
            // 4 distinct blocks: entry, then, else, merge.
            if (ReferenceEquals(merge, entry) || ReferenceEquals(merge, tTarget) || ReferenceEquals(merge, fTarget)) return false;

            // The branch condition must be a lane-variant comparison we can emit as a v128 mask.
            var cond = ifb.Condition.Resolve();
            var analysis = WasmSimdAnalysis.Analyze(Method, _indexParam, out var laneVariant);
            if (laneVariant.Count == 0) return false;          // Analyze early-rejected (barrier/atomic/warp)
            if (cond is not CompareValue cmp || !laneVariant.Contains(cmp) || MapCompare(cmp) == 0) return false;

            // then/else MUST be side-effect-free (both run for all lanes). The store is in the merge block.
            foreach (var sideBlock in new[] { tTarget, fTarget })
                foreach (var ve in sideBlock)
                    if (ve.Value is Store or GenericAtomic or AtomicCAS or global::ILGPU.IR.Values.Barrier or MemoryBarrier or PredicateBarrier or MethodCall or Alloca)
                        return false; // side effect ⇒ cannot if-convert (would run on inactive lanes)

            // Merge phis (the diamond results) must select between the two sides and be a 4-lane class.
            var mergePhis = new List<PhiValue>();
            foreach (var ve in merge)
                if (ve.Value is PhiValue phi)
                {
                    if (phi.Count != 2) return false;
                    bool hasT = false, hasF = false;
                    for (int j = 0; j < phi.Count; j++)
                    {
                        if (ReferenceEquals(phi.Sources[j], tTarget)) hasT = true;
                        else if (ReferenceEquals(phi.Sources[j], fTarget)) hasF = true;
                    }
                    if (!hasT || !hasF) return false;
                    if (ClassOf(phi.Type) == LaneClass.None) return false; // must be a v128 (bitselect) result (4-lane or 2-lane)
                    mergePhis.Add(phi);
                }
            if (mergePhis.Count == 0) return false;

            // Class-gate every non-phi value (phis handled; terminators structural).
            // (2-lane f64/i64 values ARE allowed — the diamond double-pumps them, incl. the mask + bitselect.)
            foreach (var b in new[] { entry, tTarget, fTarget, merge })
                foreach (var ve in b)
                {
                    var v = ve.Value;
                    if (v is PhiValue) continue;
                    if (!IsStage3aEmittable(v, laneVariant)) return false;
                }

            // ── Save the scalar context (mirror the loop path) ──
            var savedCode = Code.ToArray();
            var savedLocals = new List<WasmLocal>(_locals);
            var savedMap = new Dictionary<string, uint>(_localMap);
            var savedNext = _nextLocalIndex;
            var savedFirstState = new Dictionary<uint, int>(_localFirstState);
            var savedCrosses = new HashSet<uint>(_localCrossesState);
            bool savedStateMachine = _isStateMachine;

            bool ok = false;
            try
            {
                Code.Clear();
                _locals.Clear();
                var paramMap = savedMap.Where(kv => kv.Value < _paramCount).ToDictionary(kv => kv.Key, kv => kv.Value);
                _localMap.Clear();
                foreach (var kv in paramMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = (uint)_paramCount;
                _localFirstState.Clear();
                _localCrossesState.Clear();
                _simdV128StoreCount = 0;
                _simdV128Values.Clear();
                _simdHiLocal.Clear();
                _isStateMachine = false;

                // Pre-allocate the merge result phi locals (v128; 2-lane f64/i64 phis get a hi half too).
                foreach (var phi in mergePhis)
                {
                    AllocateLocal(phi, WasmOpCodes.V128); _simdV128Values.Add(phi);
                    if (Is2Lane(ClassOf(phi.Type))) _simdHiLocal[phi] = AllocateNewLocal(WasmOpCodes.V128);
                }

                // entry values (incl. the lane-variant compare → v128 mask), then BOTH sides unconditionally.
                foreach (var ve in entry) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                foreach (var ve in tTarget) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                foreach (var ve in fTarget) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }

                // Merge each result phi: bitselect(trueTargetVal, falseTargetVal, mask).
                foreach (var phi in mergePhis)
                {
                    Value trueOp = null!, falseOp = null!;
                    for (int j = 0; j < phi.Count; j++)
                    {
                        if (ReferenceEquals(phi.Sources[j], tTarget)) trueOp = phi[j].Resolve();
                        else if (ReferenceEquals(phi.Sources[j], fTarget)) falseOp = phi[j].Resolve();
                    }
                    if (trueOp == null || falseOp == null) return false;
                    if (Is2Lane(ClassOf(phi.Type)))
                    {
                        // 2-lane (f64/i64) diamond: bitselect each half with the matching mask half.
                        if (!_simdHiLocal.TryGetValue(cmp, out var cmpHi)) return false;
                        if (!_simdHiLocal.TryGetValue(phi, out var phiHi)) return false;
                        if (!Push2Lane(trueOp, false, laneVariant)) return false;
                        if (!Push2Lane(falseOp, false, laneVariant)) return false;
                        EmitGetLocal(cmp);                                // mask lo
                        WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.V128Bitselect);
                        WasmModuleBuilder.EmitLocalSet(Code, GetLocal(phi));
                        if (!Push2Lane(trueOp, true, laneVariant)) return false;
                        if (!Push2Lane(falseOp, true, laneVariant)) return false;
                        WasmModuleBuilder.EmitLocalGet(Code, cmpHi);      // mask hi
                        WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.V128Bitselect);
                        WasmModuleBuilder.EmitLocalSet(Code, phiHi);
                        continue;
                    }
                    if (!PushAsV128(trueOp, laneVariant)) return false;   // selected where cond (mask) = 1
                    if (!PushAsV128(falseOp, laneVariant)) return false;  // selected where cond = 0
                    EmitGetLocal(cmp);                                    // the v128 mask
                    WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.V128Bitselect);
                    WasmModuleBuilder.EmitLocalSet(Code, GetLocal(phi));
                }

                // merge non-phi values (the store) + return 0.
                foreach (var ve in merge) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                if (_simdV128StoreCount == 0) return false;
                if (merge.Terminator != null) GenerateCodeFor(merge.Terminator);
                WasmModuleBuilder.EmitI32Const(Code, 0);

                SimdKernelCode = Code.ToArray();
                SimdKernelLocals = new List<WasmLocal>(_locals);
                HasSimdKernel = true;
                ok = true;
                return true;
            }
            finally
            {
                Code.Clear(); Code.AddRange(savedCode);
                _locals.Clear(); _locals.AddRange(savedLocals);
                _localMap.Clear(); foreach (var kv in savedMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = savedNext;
                _localFirstState.Clear(); foreach (var kv in savedFirstState) _localFirstState[kv.Key] = kv.Value;
                _localCrossesState.Clear(); foreach (var x in savedCrosses) _localCrossesState.Add(x);
                _isStateMachine = savedStateMachine;
                if (!ok) { HasSimdKernel = false; SimdKernelCode = null; SimdKernelLocals = null; }
            }
        }

        /// <summary>
        /// Stage-3b MASKED (conditional) STORE: vectorizes <c>if (cond) o[i] = v;</c> — a 3-block shape
        /// (entry[cond, IfBranch] → then[pure compute + Store, → merge], merge[return]; the other IfBranch
        /// edge skips straight to merge). wasm SIMD has no masked store, so: compute the per-lane MASK, run
        /// the then-side's PURE compute SPECULATIVELY for all 4 lanes (safe — unit-stride loads are in-bounds
        /// for the by-4 group; gather/div/atomic/call sides BAIL), then per lane emit a wasm `if (maskLane)
        /// { scalar store }`. ILGPU often INVERTS the condition (store on the false edge); when the store is
        /// on the ifFALSE path the mask is `v128.not`'d. 4-lane (f32/i32) only. Anything else ⇒ scalar.
        /// </summary>
        private bool TryGenerateSimdMaskedStoreKernel()
        {
            if (_blockCount != 3) return false;
            var cfg = Method.Blocks.CreateCFG();
            if (cfg.CreateLoops().Count != 0) return false;   // acyclic only
            var entry = Method.Blocks.First();
            if (entry.Terminator is not IfBranch ifb) return false;
            var tT = ifb.TrueTarget; var fT = ifb.FalseTarget;
            if (ReferenceEquals(tT, fT)) return false;

            // One IfBranch target is the THEN block (has a Store, unconditionally branches to MERGE); the
            // other IS merge (returns). Identify which, and whether the store is on the true or false edge.
            BasicBlock thenB, mergeB; bool storeOnTrue;
            if (tT.Terminator is UnconditionalBranch tb && ReferenceEquals(tb.Target, fT) && fT.Terminator is ReturnTerminator)
            { thenB = tT; mergeB = fT; storeOnTrue = true; }
            else if (fT.Terminator is UnconditionalBranch fb && ReferenceEquals(fb.Target, tT) && tT.Terminator is ReturnTerminator)
            { thenB = fT; mergeB = tT; storeOnTrue = false; }
            else return false;

            var analysis = WasmSimdAnalysis.Analyze(Method, _indexParam, out var laneVariant);
            if (laneVariant.Count == 0) return false; // barrier/atomic/warp early-reject
            if (ifb.Condition.Resolve() is not CompareValue cmp || !laneVariant.Contains(cmp) || MapCompare(cmp) == 0)
                return false; // need a lane-variant compare → v128 mask (4-lane f32/i32, or 2-lane f64/i64)
            bool cond2lane = Is2Lane(ClassOf(cmp.Left.Resolve().Type)); // f64/i64 compare → lo+hi 2-lane mask

            // then-block: collect the Store(s); everything else must be SPECULATION-SAFE pure compute.
            var stores = new List<Store>();
            foreach (var ve in thenB)
            {
                var v = ve.Value;
                if (v is Store st)
                {
                    var svc = ClassOf(st.Value.Resolve().Type);
                    if (svc == LaneClass.None) return false;          // unhandled store-value class
                    if (Is2Lane(svc) != cond2lane) return false;      // mask width must match value width (lane count)
                    if (st.Target.Resolve() is LoadElementAddress stl && IsGatherLEA(stl)) return false; // scatter-store: later
                    stores.Add(st);
                    continue;
                }
                if (v is GenericAtomic or AtomicCAS or global::ILGPU.IR.Values.Barrier or MemoryBarrier or PredicateBarrier or MethodCall or Alloca)
                    return false;
                if (v is Load gl && gl.Source.Resolve() is LoadElementAddress gle && IsGatherLEA(gle)) return false; // gather: unsafe to speculate
                if (v is BinaryArithmeticValue dv && (dv.Kind == BinaryArithmeticKind.Div || dv.Kind == BinaryArithmeticKind.Rem)) return false; // may trap
                if (!(v.Type is AddressSpaceType) && laneVariant.Contains(v) && ClassOf(v.Type) == LaneClass.None) return false; // unhandled lane-variant
            }
            if (stores.Count == 0) return false;

            // ── Save the scalar context ──
            var savedCode = Code.ToArray();
            var savedLocals = new List<WasmLocal>(_locals);
            var savedMap = new Dictionary<string, uint>(_localMap);
            var savedNext = _nextLocalIndex;
            var savedFirstState = new Dictionary<uint, int>(_localFirstState);
            var savedCrosses = new HashSet<uint>(_localCrossesState);
            bool savedStateMachine = _isStateMachine;
            bool ok = false;
            try
            {
                Code.Clear(); _locals.Clear();
                var paramMap = savedMap.Where(kv => kv.Value < _paramCount).ToDictionary(kv => kv.Key, kv => kv.Value);
                _localMap.Clear(); foreach (var kv in paramMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = (uint)_paramCount;
                _localFirstState.Clear(); _localCrossesState.Clear();
                _simdV128StoreCount = 0; _simdV128Values.Clear(); _simdHiLocal.Clear();
                _isStateMachine = false;

                // entry values (incl. the lane-variant compare → v128 mask), then the then-side PURE compute
                // (everything except the Stores) speculatively for all lanes.
                foreach (var ve in entry) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                foreach (var ve in thenB) { var v = ve.Value; if (v is PhiValue || v is Store) continue; if (!EmitSimdValue(v, laneVariant)) return false; }

                // Mask for the store: the compare's v128(s), inverted (v128.not) if the store is on the FALSE
                // edge. 4-lane = one v128 (i32x4 lanes); 2-lane (f64/i64) = lo+hi v128s (i64x2 lanes).
                Func<bool, uint> invertedMaskHalf = (hi) =>
                {
                    uint src = hi ? _simdHiLocal[cmp] : GetLocal(cmp);
                    if (storeOnTrue) return src;
                    var inv = AllocateNewLocal(WasmOpCodes.V128);
                    WasmModuleBuilder.EmitLocalGet(Code, src);
                    WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.V128Not);
                    WasmModuleBuilder.EmitLocalSet(Code, inv);
                    return inv;
                };
                uint maskLo = invertedMaskHalf(false);
                uint maskHi = cond2lane ? invertedMaskHalf(true) : 0u;

                // Per-store, per-lane: if (maskLane) o[i+lane] = value[lane].
                foreach (var st in stores)
                {
                    var sv = st.Value.Resolve();
                    var svc = ClassOf(sv.Type);
                    var tgt = st.Target.Resolve(); // scalar lane-base byte address (unit-stride)
                    if (!cond2lane)
                    {
                        // 4-lane (f32/i32): one v128 value + one i32x4 mask, 4-byte scalar stores.
                        bool isF32 = svc == LaneClass.F32x4;
                        byte storeOp = isF32 ? WasmOpCodes.F32Store : WasmOpCodes.I32Store;
                        uint extractOp = isF32 ? WasmOpCodes.F32x4ExtractLane : WasmOpCodes.I32x4ExtractLane;
                        var valLocal = AllocateNewLocal(WasmOpCodes.V128);
                        if (!PushAsV128(sv, laneVariant)) return false;
                        WasmModuleBuilder.EmitLocalSet(Code, valLocal);
                        for (byte lane = 0; lane < 4; lane++)
                        {
                            WasmModuleBuilder.EmitLocalGet(Code, maskLo);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.I32x4ExtractLane, lane); // 0 / -1
                            Code.Add(WasmOpCodes.If); Code.Add(WasmOpCodes.Void);
                            EmitGetLocal(tgt);
                            if (lane > 0) { WasmModuleBuilder.EmitI32Const(Code, lane * 4); Code.Add(WasmOpCodes.I32Add); }
                            WasmModuleBuilder.EmitLocalGet(Code, valLocal);
                            WasmModuleBuilder.EmitSimdLane(Code, extractOp, lane);
                            WasmModuleBuilder.EmitStore(Code, storeOp, 2, 0);
                            Code.Add(WasmOpCodes.End);
                        }
                    }
                    else
                    {
                        // 2-lane (f64/i64): lo+hi value v128s + lo+hi i64x2 mask, 8-byte scalar stores. Global
                        // lane g: half = g<2 ? lo : hi, lane-in-half = g&1.
                        bool isF64 = svc == LaneClass.F64x2;
                        byte storeOp = isF64 ? WasmOpCodes.F64Store : WasmOpCodes.I64Store;
                        uint extractOp = isF64 ? WasmOpCodes.F64x2ExtractLane : WasmOpCodes.I64x2ExtractLane;
                        var valLo = AllocateNewLocal(WasmOpCodes.V128);
                        if (!Push2Lane(sv, false, laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, valLo);
                        var valHi = AllocateNewLocal(WasmOpCodes.V128);
                        if (!Push2Lane(sv, true, laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, valHi);
                        for (byte g = 0; g < 4; g++)
                        {
                            uint maskHalf = g < 2 ? maskLo : maskHi;
                            uint valHalf = g < 2 ? valLo : valHi;
                            byte half = (byte)(g & 1);
                            WasmModuleBuilder.EmitLocalGet(Code, maskHalf);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.I64x2ExtractLane, half); // 0 / -1 (i64)
                            Code.Add(WasmOpCodes.I64Eqz); Code.Add(WasmOpCodes.I32Eqz);               // != 0 -> 1
                            Code.Add(WasmOpCodes.If); Code.Add(WasmOpCodes.Void);
                            EmitGetLocal(tgt);
                            if (g > 0) { WasmModuleBuilder.EmitI32Const(Code, g * 8); Code.Add(WasmOpCodes.I32Add); } // f64/i64 = 8 bytes
                            WasmModuleBuilder.EmitLocalGet(Code, valHalf);
                            WasmModuleBuilder.EmitSimdLane(Code, extractOp, half);
                            WasmModuleBuilder.EmitStore(Code, storeOp, 3, 0);
                            Code.Add(WasmOpCodes.End);
                        }
                    }
                    _simdV128StoreCount++;
                }

                // merge block values (typically none) + return 0.
                foreach (var ve in mergeB) { var v = ve.Value; if (v is PhiValue) continue; if (!EmitSimdValue(v, laneVariant)) return false; }
                if (_simdV128StoreCount == 0) return false;
                if (mergeB.Terminator != null) GenerateCodeFor(mergeB.Terminator);
                WasmModuleBuilder.EmitI32Const(Code, 0);

                SimdKernelCode = Code.ToArray();
                SimdKernelLocals = new List<WasmLocal>(_locals);
                HasSimdKernel = true; ok = true;
                return true;
            }
            finally
            {
                Code.Clear(); Code.AddRange(savedCode);
                _locals.Clear(); _locals.AddRange(savedLocals);
                _localMap.Clear(); foreach (var kv in savedMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = savedNext;
                _localFirstState.Clear(); foreach (var kv in savedFirstState) _localFirstState[kv.Key] = kv.Value;
                _localCrossesState.Clear(); foreach (var x in savedCrosses) _localCrossesState.Add(x);
                _isStateMachine = savedStateMachine;
                if (!ok) { HasSimdKernel = false; SimdKernelCode = null; SimdKernelLocals = null; }
            }
        }

        /// <summary>
        /// General ACYCLIC pure-select region (Stage-3b, beyond the single diamond): chained / multiple
        /// data-dependent ternaries (`t = c1?a:b; o = c2?t:c`) lower to a DAG of branch diamonds (>4 blocks)
        /// that the single-diamond detector can't match. If-convert it: no loops, all blocks pure (stores
        /// only in the always-executed exit), emit every block's pure compute SPECULATIVELY in topological
        /// (block) order, and resolve EACH 2-source phi via `v128.bitselect(trueSrc, falseSrc, mask)` where
        /// the mask is its CONTROLLING IfBranch's compare (the single IfBranch both phi predecessors descend
        /// from). 4-lane and 2-lane masks/phis. A phi with >2 sources (NESTED diamond - needs a
        /// control-dependence tree) or no single controlling branch ⇒ bail to scalar. Subsumes the single
        /// diamond (which runs first); this handles the chains.
        /// </summary>
        private bool TryGenerateSimdAcyclicKernel()
        {
            var cfg = Method.Blocks.CreateCFG();
            if (cfg.CreateLoops().Count != 0) return false;             // acyclic only
            var analysis = WasmSimdAnalysis.Analyze(Method, _indexParam, out var laneVariant);
            if (laneVariant.Count == 0) return false;                   // barrier/atomic/warp early-reject

            BasicBlock exit = null;
            foreach (var b in Method.Blocks)
                if (b.Terminator is ReturnTerminator) { if (exit != null) return false; exit = b; }
            if (exit == null) return false;

            // Validate + plan every phi: each source's control-dependence PATH (the chain of IfBranch
            // conditions+edges from entry to its predecessor) → a bitselect TREE (2-source chained = 1
            // bitselect; N-source nested = a tree).
            var plans = new Dictionary<PhiValue, List<(Value val, List<(CompareValue cond, bool edge)> path)>>();
            foreach (var b in Method.Blocks)
                foreach (var ve in b)
                {
                    var v = ve.Value;
                    if (v is PhiValue phi)
                    {
                        var plan = ResolvePhiTree(phi, laneVariant);
                        if (plan == null) return false;
                        plans[phi] = plan;
                        continue;
                    }
                    if (v is Store st)
                    {
                        if (!ReferenceEquals(b, exit)) return false;     // a store off the always-executed path needs masking
                        if (st.Target.Resolve() is LoadElementAddress stl && IsGatherLEA(stl)) return false; // scatter: later
                        if (ClassOf(st.Value.Resolve().Type) == LaneClass.None) return false;
                        continue;
                    }
                    if (v is GenericAtomic or AtomicCAS or global::ILGPU.IR.Values.Barrier or MemoryBarrier or PredicateBarrier or MethodCall or Alloca)
                        return false;
                    if (v is Load gl && gl.Source.Resolve() is LoadElementAddress gle && IsGatherLEA(gle)) return false; // gather: unsafe to speculate
                    if (v is BinaryArithmeticValue dv && (dv.Kind == BinaryArithmeticKind.Div || dv.Kind == BinaryArithmeticKind.Rem)) return false;
                    if (v.Type is AddressSpaceType) continue;            // address: emitted scalar
                    if (!laneVariant.Contains(v)) continue;             // invariant: emitted scalar
                    if (!IsStage3aEmittable(v, laneVariant)) return false;
                }
            if (plans.Count == 0) return false; // need at least one select; the simple single diamond was
                                                // already taken by TryGenerateSimdDiamondKernel (runs first),
                                                // so a 1-phi kernel reaching here is one it rejected (e.g. a
                                                // 3-source nested phi, or a non-canonical diamond shape).

            // ── save context ──
            var savedCode = Code.ToArray();
            var savedLocals = new List<WasmLocal>(_locals);
            var savedMap = new Dictionary<string, uint>(_localMap);
            var savedNext = _nextLocalIndex;
            var savedFirstState = new Dictionary<uint, int>(_localFirstState);
            var savedCrosses = new HashSet<uint>(_localCrossesState);
            bool savedStateMachine = _isStateMachine;
            bool ok = false;
            try
            {
                Code.Clear(); _locals.Clear();
                var paramMap = savedMap.Where(kv => kv.Value < _paramCount).ToDictionary(kv => kv.Key, kv => kv.Value);
                _localMap.Clear(); foreach (var kv in paramMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = (uint)_paramCount;
                _localFirstState.Clear(); _localCrossesState.Clear();
                _simdV128StoreCount = 0; _simdV128Values.Clear(); _simdHiLocal.Clear();
                _isStateMachine = false;

                // Topological (block) order: defs precede uses, so each phi's controlling mask + source values
                // are already emitted when we resolve it at its block head.
                foreach (var b in Method.Blocks)
                {
                    foreach (var ve in b)
                        if (ve.Value is PhiValue phi)
                            if (!EmitPhiTree(phi, plans[phi], laneVariant)) return false;
                    foreach (var ve in b)
                    {
                        var v = ve.Value;
                        if (v is PhiValue) continue;
                        if (!EmitSimdValue(v, laneVariant)) return false;
                    }
                }
                if (_simdV128StoreCount == 0) return false;
                if (exit.Terminator != null) GenerateCodeFor(exit.Terminator);
                WasmModuleBuilder.EmitI32Const(Code, 0);

                SimdKernelCode = Code.ToArray();
                SimdKernelLocals = new List<WasmLocal>(_locals);
                HasSimdKernel = true; ok = true;
                return true;
            }
            finally
            {
                Code.Clear(); Code.AddRange(savedCode);
                _locals.Clear(); _locals.AddRange(savedLocals);
                _localMap.Clear(); foreach (var kv in savedMap) _localMap[kv.Key] = kv.Value;
                _nextLocalIndex = savedNext;
                _localFirstState.Clear(); foreach (var kv in savedFirstState) _localFirstState[kv.Key] = kv.Value;
                _localCrossesState.Clear(); foreach (var x in savedCrosses) _localCrossesState.Add(x);
                _isStateMachine = savedStateMachine;
                if (!ok) { HasSimdKernel = false; SimdKernelCode = null; SimdKernelLocals = null; }
            }
        }

        /// <summary>Plans a merge phi as a bitselect TREE: each source gets its control-dependence PATH (the
        /// chain of (IfBranch compare, edge) from entry down to its predecessor). 2-source chained = a path
        /// length 1 each (1 bitselect); N-source nested = paths that share a prefix then diverge (a tree).
        /// Returns null (bail) if the phi isn't a per-lane select, any controlling branch isn't a lane-variant
        /// mapped compare of matching lane width, or the paths don't form a resolvable select tree.</summary>
        private List<(Value val, List<(CompareValue cond, bool edge)> path)> ResolvePhiTree(PhiValue phi, HashSet<Value> laneVariant, BasicBlock headerStop = null)
        {
            if (!laneVariant.Contains(phi)) return null;            // a uniform phi isn't a per-lane select
            if (ClassOf(phi.Type) == LaneClass.None) return null;
            if (phi.Count < 2) return null;
            bool phi2lane = Is2Lane(ClassOf(phi.Type));
            var srcs = new List<(Value val, List<(CompareValue cond, bool edge)> path)>();
            for (int j = 0; j < phi.Count; j++)
            {
                var path = ComputeControlPath(phi.Sources[j], phi.BasicBlock, laneVariant, phi2lane, headerStop);
                if (path == null || path.Count == 0) return null;  // unreachable / invalid controlling branch
                srcs.Add((phi[j].Resolve(), path));
            }
            // Dry-run the tree partition (depth 0) to confirm it resolves.
            if (!ValidateSelectTree(srcs.Select(s => (s.val, s.path, 0)).ToList())) return null;
            return srcs;
        }

        /// <summary>The control-dependence path of a predecessor block: walk up via the IfBranch whose edge
        /// targets the current block, collecting (compare, edge), entry→pred order. Returns null if a
        /// controlling branch's condition isn't a lane-variant mapped compare of the required lane width.</summary>
        private List<(CompareValue cond, bool edge)> ComputeControlPath(BasicBlock pred, BasicBlock phiBlock, HashSet<Value> laneVariant, bool need2lane, BasicBlock headerStop = null)
        {
            var rev = new List<(CompareValue cond, bool edge)>();
            // Innermost: if the predecessor's OWN terminator is an IfBranch that goes straight to the phi
            // block (the "empty-else" diamond - a `if(c) acc+=x` whose false edge falls through to the merge),
            // that branch+edge IS the controlling condition for this source.
            if (pred.Terminator is IfBranch ownIf && (ReferenceEquals(ownIf.TrueTarget, phiBlock) || ReferenceEquals(ownIf.FalseTarget, phiBlock)))
            {
                if (ownIf.Condition.Resolve() is not CompareValue oc || !laneVariant.Contains(oc) || MapCompare(oc) == 0) return null;
                if (Is2Lane(ClassOf(oc.Left.Resolve().Type)) != need2lane) return null;
                rev.Add((oc, ReferenceEquals(ownIf.TrueTarget, phiBlock)));
            }
            // Walk up to the always-executed spine. A path is only a correct lane mask if every block on it
            // has exactly ONE incoming edge: a block reached two ways (X -> T and X -> F -> G -> T in
            // `if (a || (b && c)) v++`) runs for lanes on EITHER route, which a single (compare, edge) chain
            // cannot express. 🔴 The old walk took the FIRST IfBranch targeting a block and ignored the rest,
            // so the second route's lanes were treated as not reaching T (ShortCircuit_SharedBlockPhi on
            // Wasm: `r2 == den && q odd` lost its increment, 2026-09-28); it also stopped at a block entered
            // by an unconditional jump as if that block always ran. A join off the spine now bails to scalar.
            var cur = pred; int guard = 0;
            while (true)
            {
                if (++guard > 64) return null; // malformed / cycle guard
                if (headerStop == null && PostDominatesEntry(cur)) break;   // every lane runs cur: path complete
                if (!TrySingleIncomingEdge(cur, out var fromBlock, out var ifb, out bool edge)) return null; // a join
                if (fromBlock == null) break;                               // the entry block
                if (ifb == null) { cur = fromBlock; continue; }             // unconditional edge: fromBlock's mask
                // Inside a divergent loop, stop at the header's loop-condition branch: it is UNIFORM (all
                // active lanes are in the loop), so it must not become a per-lane select mask.
                if (headerStop != null && ReferenceEquals(fromBlock, headerStop)) break;
                if (ifb.Condition.Resolve() is not CompareValue c || !laneVariant.Contains(c) || MapCompare(c) == 0) return null;
                if (Is2Lane(ClassOf(c.Left.Resolve().Type)) != need2lane) return null;
                rev.Add((c, edge));
                cur = fromBlock;
            }
            rev.Reverse();
            return rev;
        }

        /// <summary>
        /// The one edge into <paramref name="target"/>: its source block, and the IfBranch (null for an
        /// unconditional branch) with the edge taken. False if the block has more than one incoming edge or
        /// is entered by any other terminator kind (e.g. a switch). No incoming edge (the entry block) =
        /// true with <paramref name="fromBlock"/> null. Read from the terminators, not the cached CFG.
        /// </summary>
        private bool TrySingleIncomingEdge(BasicBlock target, out BasicBlock fromBlock, out IfBranch branch, out bool isTrueEdge)
        {
            fromBlock = null; branch = null; isTrueEdge = false;
            int count = 0;
            foreach (var b in Method.Blocks)
            {
                var term = b.Terminator;
                if (term == null) continue;
                foreach (var t in term.Targets)
                {
                    if (!ReferenceEquals(t, target)) continue;
                    if (++count > 1) return false;
                    fromBlock = b;
                    switch (term)
                    {
                        case IfBranch ib:
                            branch = ib;
                            isTrueEdge = ReferenceEquals(ib.TrueTarget, target);
                            break;
                        case UnconditionalBranch:
                            break;
                        default:
                            return false;
                    }
                }
            }
            return true;
        }

        /// <summary>
        /// True if every path from the entry block to the (single) return block passes through
        /// <paramref name="block"/> - i.e. every lane executes it.
        /// </summary>
        private bool PostDominatesEntry(BasicBlock block)
        {
            var entry = Method.Blocks.First();
            if (ReferenceEquals(block, entry)) return true;
            var seen = new HashSet<BasicBlock> { block };
            var stack = new Stack<BasicBlock>();
            stack.Push(entry); seen.Add(entry);
            while (stack.Count > 0)
            {
                var b = stack.Pop();
                if (b.Terminator is ReturnTerminator) return false;   // reached an exit without passing block
                if (b.Terminator == null) continue;
                foreach (var t in b.Terminator.Targets)
                    if (seen.Add(t)) stack.Push(t);
            }
            return true;
        }

        /// <summary>Dry-run of the recursive select-tree partition: at each level all items must share the same
        /// path[depth] compare; split by edge into non-empty true/false sub-trees; recurse. A single item
        /// terminates a branch.</summary>
        private static bool ValidateSelectTree(List<(Value val, List<(CompareValue cond, bool edge)> path, int depth)> items)
        {
            if (items.Count == 1) return true;
            var d = items[0].depth;
            if (d >= items[0].path.Count) return false;
            var cond = items[0].path[d].cond;
            var t = new List<(Value, List<(CompareValue, bool)>, int)>();
            var f = new List<(Value, List<(CompareValue, bool)>, int)>();
            foreach (var it in items)
            {
                if (it.depth >= it.path.Count || !ReferenceEquals(it.path[it.depth].cond, cond)) return false;
                (it.path[it.depth].edge ? t : f).Add((it.val, it.path, it.depth + 1));
            }
            if (t.Count == 0 || f.Count == 0) return false;
            return ValidateSelectTree(t) && ValidateSelectTree(f);
        }

        /// <summary>Emits a phi as a bitselect TREE into its local(s). 4-lane = one tree; 2-lane (f64/i64) =
        /// the tree run once for lo and once for hi.</summary>
        private bool EmitPhiTree(PhiValue phi, List<(Value val, List<(CompareValue cond, bool edge)> path)> plan, HashSet<Value> laneVariant)
        {
            bool two = Is2Lane(ClassOf(phi.Type));
            var items = plan.Select(s => (s.val, s.path, 0)).ToList();
            if (!two)
            {
                var t = AllocateLocal(phi, WasmOpCodes.V128); _simdV128Values.Add(phi);
                if (!EmitSelectTree(items, false, false, laneVariant)) return false;
                WasmModuleBuilder.EmitLocalSet(Code, t);
                return true;
            }
            var lo = AllocateLocal(phi, WasmOpCodes.V128); _simdV128Values.Add(phi);
            var hi = AllocateNewLocal(WasmOpCodes.V128); _simdHiLocal[phi] = hi;
            if (!EmitSelectTree(items, false, true, laneVariant)) return false;
            WasmModuleBuilder.EmitLocalSet(Code, lo);
            if (!EmitSelectTree(items, true, true, laneVariant)) return false;
            WasmModuleBuilder.EmitLocalSet(Code, hi);
            return true;
        }

        /// <summary>Recursively emits the select tree, leaving the (lo or hi) v128 result on the stack:
        /// bitselect(resolve(trueItems), resolve(falseItems), mask) at each controlling branch; a single item
        /// is its value.</summary>
        private bool EmitSelectTree(List<(Value val, List<(CompareValue cond, bool edge)> path, int depth)> items, bool hi, bool two, HashSet<Value> laneVariant)
        {
            if (items.Count == 1)
                return two ? Push2Lane(items[0].val, hi, laneVariant) : PushAsV128(items[0].val, laneVariant);
            var d = items[0].depth;
            var cond = items[0].path[d].cond;
            var t = new List<(Value, List<(CompareValue, bool)>, int)>();
            var f = new List<(Value, List<(CompareValue, bool)>, int)>();
            foreach (var it in items)
            {
                if (it.depth >= it.path.Count || !ReferenceEquals(it.path[it.depth].cond, cond)) return false;
                (it.path[it.depth].edge ? t : f).Add((it.val, it.path, it.depth + 1));
            }
            if (t.Count == 0 || f.Count == 0) return false;
            if (!EmitSelectTree(t, hi, two, laneVariant)) return false;   // [trueVal]
            if (!EmitSelectTree(f, hi, two, laneVariant)) return false;   // [trueVal, falseVal]
            if (two && hi) { if (!_simdHiLocal.TryGetValue(cond, out var cHi)) return false; WasmModuleBuilder.EmitLocalGet(Code, cHi); }
            else EmitGetLocal(cond);                                       // [.., mask]
            WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.V128Bitselect);   // [result]
            return true;
        }

        /// <summary>SIMD lane class of a primitive type. f32→f32x4 / i32→i32x4 pack 4/v128 (the by-4
        /// dispatch's natural width). f64→f64x2 packs 2/v128 and is DOUBLE-PUMPED across the by-4 dispatch
        /// (2 v128s per value, lo=lanes[0,1] hi=lanes[2,3]). Sub-word ints + i64 are not in this set yet.</summary>
        private enum LaneClass { None, F32x4, I32x4, F64x2, I64x2 }

        /// <summary>True for the 2-lane (double-pumped) classes — f64x2 and i64x2.</summary>
        private static bool Is2Lane(LaneClass c) => c == LaneClass.F64x2 || c == LaneClass.I64x2;

        private static LaneClass ClassOf(TypeNode t) =>
            t is PrimitiveType pt
                ? pt.BasicValueType switch
                {
                    global::ILGPU.BasicValueType.Float32 => LaneClass.F32x4,
                    global::ILGPU.BasicValueType.Int32 => LaneClass.I32x4,
                    global::ILGPU.BasicValueType.Float64 => LaneClass.F64x2,
                    global::ILGPU.BasicValueType.Int64 => LaneClass.I64x2,
                    _ => LaneClass.None,
                }
                : LaneClass.None;

        /// <summary>True if <paramref name="v"/> is in the Stage-3a unit-stride elementwise class.
        /// Address / lane-invariant / terminator values are always fine (emitted scalar); lane-variant
        /// values must be a 4-lane (f32 or i32) Load / arithmetic / Store. Anything else ⇒ bail.</summary>
        private bool IsStage3aEmittable(Value v, HashSet<Value> laneVariant)
        {
            // Structs anywhere ⇒ out of class (struct snapshot path touches scratch; later increment).
            if (v.Type is StructureType) return false;

            // Pointer-typed (address) values: emitted scalar regardless of variance. OK.
            if (v.Type is AddressSpaceType) return true;

            // Lane-invariant primitives: emitted scalar + splatted on demand. OK.
            if (!laneVariant.Contains(v)) return true;

            // Lane-variant data: must be a 4-lane (f32/i32) Load / arith / Store. (An index-as-data
            // operand passes this gate but is rejected during emit by PushAsV128 — it has no v128 local.)
            switch (v)
            {
                case Load ld:
                    return ClassOf(ld.Type) != LaneClass.None && AllUsesVectorizable(ld)
                        && IsVectorAccessAddress(ld.Source.Resolve(), ld.Type, laneVariant);
                case Store st:
                    return ClassOf(st.Value.Resolve().Type) != LaneClass.None
                        && IsVectorAccessAddress(st.Target.Resolve(), st.Value.Resolve().Type, laneVariant);
                case BinaryArithmeticValue ba:
                    return SimdBinaryOk(ba) && AllUsesVectorizable(ba);
                case UnaryArithmeticValue ua:
                    return SimdUnaryOk(ua) && AllUsesVectorizable(ua);
                case ConvertValue cv:
                    return MapConvert(cv) != 0 && AllUsesVectorizable(cv);
                case CompareValue cmp:
                    return MapCompare(cmp) != 0 && AllUsesVectorizable(cmp);
                case Predicate pred:
                    return IsVectorizablePredicate(pred, laneVariant) && AllUsesVectorizable(pred);
                default:
                    // gather LEAs, shifts, f32->i32 convert, i64/f64 ⇒ later increments
                    return false;
            }
        }

        /// <summary>True iff EVERY consumer of the (about-to-be-vectorized) value <paramref name="v"/> is
        /// a use we emit as a vector: a mapped f32x4/i32x4 arithmetic operand, or the stored VALUE of a
        /// Store. Anything else — most importantly an address computation (a <c>LoadElementAddress</c>
        /// using a loaded i32 as a GATHER index, or a store TARGET) — reads the operand as a scalar i32,
        /// so vectorizing <paramref name="v"/> to a v128 would make the emitted module fail to validate
        /// (<c>i32.mul expected i32, found v128</c>). When a use is outside the vector subgraph we bail
        /// the whole kernel to the proven scalar path. This is what keeps the vectorized value-set CLOSED;
        /// it is the guard that distinguishes a unit-stride elementwise kernel (safe) from a gather/scatter
        /// kernel (an i32 index load feeding an address — Stage-3a-later). The f32-only emitter never
        /// needed this because address indices are integers, never f32.</summary>
        private bool AllUsesVectorizable(Value v)
        {
            foreach (var use in v.Uses)
            {
                var user = use.Resolve();
                switch (user)
                {
                    case BinaryArithmeticValue ba when SimdBinaryOk(ba):
                        break; // mapped binary (incl. shifts), or a per-lane pow/atan2/log_b fallback
                    case UnaryArithmeticValue ua when SimdUnaryOk(ua):
                        break; // mapped unary, per-lane transcendental, or native rcp/rsqrt
                    case ConvertValue cv when MapConvert(cv) != 0:
                        break; // mapped lane conversion consumes its source as a vector lane
                    case CompareValue cmp when MapCompare(cmp) != 0:
                        break; // feeds a vector compare (operand lane)
                    case Predicate:
                        break; // feeds a select (condition mask / true / false value)
                    case IfBranch:
                        break; // a (lane-variant) compare feeding the if-DIAMOND condition — handled by bitselect
                    case PhiValue:
                        break; // feeds a loop-carried phi (the v128 accumulator update) — see the loop path
                    case Store st when ReferenceEquals(st.Value.Resolve(), v):
                        break; // used as the stored value (vector store)
                    case LoadElementAddress lea when IsGatherLEA(lea):
                        break; // a loaded index feeding a GATHER address — handled by the gather load
                    default:
                        return false; // unit-stride address index, store target, call, struct, terminator…
                }
            }
            return true;
        }

        /// <summary>Emits a single value in the v128 pass. Returns false to bail (unhandled).</summary>
        private bool EmitSimdValue(Value v, HashSet<Value> laneVariant)
        {
            // A GATHER address (LEA whose offset is a loaded index) is NOT emitted on its own — its
            // per-lane addresses are computed inside the gather load below. Emitting it scalar would feed
            // the v128 index into the scalar LEA path (type error). Intercept BEFORE the address branch.
            if (v is LoadElementAddress glea && IsGatherLEA(glea)) return true;

            // Address values + lane-invariant values: reuse the PROVEN scalar emission verbatim
            // (produces a scalar local — the lane-base address, or a uniform scalar to splat later).
            if (v.Type is AddressSpaceType || !laneVariant.Contains(v))
            {
                GenerateCodeFor(v);
                return true;
            }

            // 2-lane (f64x2) lane-variant values are DOUBLE-PUMPED (2 v128s); a separate emitter keeps the
            // proven 4-lane path below untouched. A Store is void-typed, so route it by its VALUE's class
            // (else an f64 store falls through to the 4-lane Store case and writes only the lo v128 — the
            // hi lanes [2,3] would never be stored).
            if (Is2Lane(ClassOf(v.Type))
                || (v is Store st2l && Is2Lane(ClassOf(st2l.Value.Resolve().Type)))
                || (v is CompareValue cc2l && Is2Lane(ClassOf(cc2l.Left.Resolve().Type)))) // 2-lane mask (f64/i64 diamond cond)
                return Emit2LaneValue(v, laneVariant);

            switch (v)
            {
                case Load ld:
                {
                    if (ClassOf(ld.Type) == LaneClass.None) return false;
                    var target = AllocateLocal(ld, WasmOpCodes.V128);
                    if (IsGatherLoad(ld))
                    {
                        // wasm SIMD has no gather: build the result lane-by-lane.
                        // addr_lane = base + extract_lane(indexV128, lane) * elemSize; scalar load; replace_lane.
                        var lea = (LoadElementAddress)ld.Source.Resolve();
                        var baseAddr = lea.Source.Resolve();           // the array base pointer (uniform/scalar)
                        var indexV = lea.Offset.Resolve();             // the loaded index (a v128 of 4 indices)
                        if (!_simdV128Values.Contains(indexV)) return false; // index must be a materialized v128
                        bool isF32 = ClassOf(ld.Type) == LaneClass.F32x4;
                        byte loadOp = isF32 ? WasmOpCodes.F32Load : WasmOpCodes.I32Load;
                        uint replaceOp = isF32 ? WasmOpCodes.F32x4ReplaceLane : WasmOpCodes.I32x4ReplaceLane;
                        for (byte lane = 0; lane < 4; lane++)
                        {
                            WasmModuleBuilder.EmitLocalGet(Code, target); // current v128 (zero-init at lane 0)
                            EmitGetLocal(baseAddr);                     // i32 base ptr
                            EmitGetLocal(indexV);                       // v128 indices
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.I32x4ExtractLane, lane); // i32 idx
                            WasmModuleBuilder.EmitI32Const(Code, 4);    // elemSize (f32/i32 = 4 bytes)
                            Code.Add(WasmOpCodes.I32Mul);
                            Code.Add(WasmOpCodes.I32Add);               // byte address
                            WasmModuleBuilder.EmitLoad(Code, loadOp, 2, 0); // scalar load
                            WasmModuleBuilder.EmitSimdLane(Code, replaceOp, lane); // -> v128 with lane filled
                            WasmModuleBuilder.EmitLocalSet(Code, target);
                        }
                        _simdV128Values.Add(ld);
                        return true;
                    }
                    EmitGetLocal(ld.Source.Resolve());                 // scalar lane-base byte address
                    WasmModuleBuilder.EmitSimdMem(Code, WasmOpCodes.V128Load, 2, 0); // 4-byte align, unit-stride
                    WasmModuleBuilder.EmitLocalSet(Code, target);
                    _simdV128Values.Add(ld);
                    return true;
                }
                case BinaryArithmeticValue ba when ba.Kind == BinaryArithmeticKind.Shl || ba.Kind == BinaryArithmeticKind.Shr:
                {
                    // i32x4 shift: (v128 value, SCALAR i32 count) -> v128. The count is a single i32 (NOT a
                    // lane), so it MUST be lane-invariant (uniform) — core SIMD has no per-lane variable
                    // shift. Both wasm i32x4.shl and scalar i32.shl mask the count to & 31, so cross-mode exact.
                    if (ClassOf(ba.Type) != LaneClass.I32x4) return false;
                    var count = ba.Right.Resolve();
                    if (laneVariant.Contains(count)) return false;    // per-lane count ⇒ scalar fallback
                    bool u = (ba.Flags & ArithmeticFlags.Unsigned) == ArithmeticFlags.Unsigned;
                    uint sop = ba.Kind == BinaryArithmeticKind.Shl ? WasmOpCodes.I32x4Shl
                        : u ? WasmOpCodes.I32x4ShrU : WasmOpCodes.I32x4ShrS;
                    var starget = AllocateLocal(ba, WasmOpCodes.V128);
                    if (!PushAsV128(ba.Left.Resolve(), laneVariant)) return false; // v128 value
                    EmitGetLocal(count);                              // scalar i32 count (uniform)
                    WasmModuleBuilder.EmitSimd(Code, sop);
                    WasmModuleBuilder.EmitLocalSet(Code, starget);
                    _simdV128Values.Add(ba);
                    return true;
                }
                case BinaryArithmeticValue ba:
                {
                    uint op = MapBinary(ba);
                    if (op == 0)
                    {
                        // Binary transcendental (pow/atan2, or log_b = log(a)/log(b)): wasm SIMD has no such
                        // op, so PER-LANE scalar via the SAME Math import the scalar path uses. f32x4 only,
                        // cross-mode EXACT (per-lane scalar op == scalar op).
                        string mname = ClassOf(ba.Type) == LaneClass.F32x4 ? PerLaneBinaryMathName(ba.Kind) : null;
                        if (mname == null || !MathImports.TryGetValue(mname, out var fidx)) return false;
                        bool isBinLog = ba.Kind == BinaryArithmeticKind.BinaryLogF; // mname=="log": EmitLogToBase
                        uint logValue = isBinLog ? AllocateNewLocal(WasmOpCodes.F64) : 0, logBase = isBinLog ? AllocateNewLocal(WasmOpCodes.F64) : 0;
                        var t = AllocateLocal(ba, WasmOpCodes.V128);
                        var lL = AllocateNewLocal(WasmOpCodes.V128);
                        if (!PushAsV128(ba.Left.Resolve(), laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, lL);
                        var rL = AllocateNewLocal(WasmOpCodes.V128);
                        if (!PushAsV128(ba.Right.Resolve(), laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, rL);
                        WasmModuleBuilder.EmitLocalGet(Code, lL); WasmModuleBuilder.EmitLocalSet(Code, t); // seed
                        for (byte lane = 0; lane < 4; lane++)
                        {
                            WasmModuleBuilder.EmitLocalGet(Code, t);                                       // [v128]
                            WasmModuleBuilder.EmitLocalGet(Code, lL);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F32x4ExtractLane, lane);
                            Code.Add(WasmOpCodes.F64PromoteF32);                                            // left f64
                            if (isBinLog) WasmModuleBuilder.EmitLocalSet(Code, logValue);
                            WasmModuleBuilder.EmitLocalGet(Code, rL);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F32x4ExtractLane, lane);
                            Code.Add(WasmOpCodes.F64PromoteF32);                                            // right f64
                            if (isBinLog) { WasmModuleBuilder.EmitLocalSet(Code, logBase); EmitLogToBase(logValue, logBase, fidx); }
                            else WasmModuleBuilder.EmitCall(Code, fidx);                                    // pow/atan2(l,r)
                            Code.Add(WasmOpCodes.F32DemoteF64);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F32x4ReplaceLane, lane);
                            WasmModuleBuilder.EmitLocalSet(Code, t);
                        }
                        _simdV128Values.Add(ba);
                        return true;
                    }
                    var target = AllocateLocal(ba, WasmOpCodes.V128);
                    if (!PushAsV128(ba.Left.Resolve(), laneVariant)) return false;
                    if (!PushAsV128(ba.Right.Resolve(), laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);              // f32x4/i32x4 op (NO fused FMA)
                    WasmModuleBuilder.EmitLocalSet(Code, target);
                    _simdV128Values.Add(ba);
                    return true;
                }
                case UnaryArithmeticValue ua:
                {
                    uint op = MapUnary(ua);
                    if (op == 0 && ClassOf(ua.Type) == LaneClass.F32x4
                        && (ua.Kind == UnaryArithmeticKind.RcpF || ua.Kind == UnaryArithmeticKind.RsqrtF))
                    {
                        // Reciprocal / reciprocal-sqrt: NATIVE v128 (not per-lane) - 1/x and 1/sqrt(x) mirror
                        // the scalar f32.div(1, [sqrt] x) exactly (same IEEE div) -> bit-identical cross-mode.
                        var t = AllocateLocal(ua, WasmOpCodes.V128);
                        WasmModuleBuilder.EmitF32Const(Code, 1.0f);
                        WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F32x4Splat);    // [1,1,1,1]
                        if (!PushAsV128(ua.Value.Resolve(), laneVariant)) return false;
                        if (ua.Kind == UnaryArithmeticKind.RsqrtF) WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F32x4Sqrt);
                        WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F32x4Div);       // 1 / (x | sqrt x)
                        WasmModuleBuilder.EmitLocalSet(Code, t);
                        _simdV128Values.Add(ua);
                        return true;
                    }
                    if (op == 0)
                    {
                        // Transcendental/trig (sin/cos/exp/log/tanh/...): wasm SIMD has no such op, so fall
                        // back to PER-LANE scalar (extract f32 lane -> the SAME Math import the scalar path
                        // uses -> replace into the result v128). f32x4 only. Cross-mode EXACT (per-lane scalar
                        // op == scalar op). Lets a kernel with a transcendental still vectorize its other ALU.
                        string mathName = ClassOf(ua.Type) == LaneClass.F32x4 ? PerLaneMathImport(ua.Kind) : null;
                        if (mathName == null || !MathImports.TryGetValue(mathName, out var funcIdx)) return false;
                        var t = AllocateLocal(ua, WasmOpCodes.V128);
                        var srcLocal = AllocateNewLocal(WasmOpCodes.V128);
                        if (!PushAsV128(ua.Value.Resolve(), laneVariant)) return false;
                        WasmModuleBuilder.EmitLocalSet(Code, srcLocal);
                        WasmModuleBuilder.EmitLocalGet(Code, srcLocal);
                        WasmModuleBuilder.EmitLocalSet(Code, t); // seed result (lanes overwritten below)
                        for (byte lane = 0; lane < 4; lane++)
                        {
                            WasmModuleBuilder.EmitLocalGet(Code, t);                                  // [v128]
                            WasmModuleBuilder.EmitLocalGet(Code, srcLocal);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F32x4ExtractLane, lane);  // [v128, f32]
                            Code.Add(WasmOpCodes.F64PromoteF32);                                       // import is f64->f64
                            WasmModuleBuilder.EmitCall(Code, funcIdx);
                            if (ua.Kind == UnaryArithmeticKind.Log10F) { WasmModuleBuilder.EmitF64Const(Code, 2.302585092994046); Code.Add(WasmOpCodes.F64Div); }
                            Code.Add(WasmOpCodes.F32DemoteF64);                                        // [v128, f32 result]
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F32x4ReplaceLane, lane);  // [v128']
                            WasmModuleBuilder.EmitLocalSet(Code, t);
                        }
                        _simdV128Values.Add(ua);
                        return true;
                    }
                    var target = AllocateLocal(ua, WasmOpCodes.V128);
                    if (!PushAsV128(ua.Value.Resolve(), laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);
                    WasmModuleBuilder.EmitLocalSet(Code, target);
                    _simdV128Values.Add(ua);
                    return true;
                }
                case ConvertValue cv:
                {
                    uint op = MapConvert(cv);
                    if (op == 0) return false;
                    var target = AllocateLocal(cv, WasmOpCodes.V128);
                    if (!PushAsV128(cv.Value.Resolve(), laneVariant)) return false; // source v128 (i32x4)
                    WasmModuleBuilder.EmitSimd(Code, op);                             // -> f32x4
                    WasmModuleBuilder.EmitLocalSet(Code, target);
                    _simdV128Values.Add(cv);
                    return true;
                }
                case CompareValue cmp:
                {
                    uint op = MapCompare(cmp);
                    if (op == 0) return false;
                    var target = AllocateLocal(cmp, WasmOpCodes.V128);               // the per-lane mask
                    if (!PushAsV128(cmp.Left.Resolve(), laneVariant)) return false;
                    if (!PushAsV128(cmp.Right.Resolve(), laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);                             // f32x4/i32x4 compare -> mask
                    WasmModuleBuilder.EmitLocalSet(Code, target);
                    _simdV128Values.Add(cmp);
                    return true;
                }
                case Predicate pred:
                {
                    if (!IsVectorizablePredicate(pred, laneVariant)) return false;
                    var target = AllocateLocal(pred, WasmOpCodes.V128);
                    // v128.bitselect(trueVal, falseVal, mask): selects trueVal lanes where mask bits are 1.
                    if (!PushAsV128(pred.TrueValue.Resolve(), laneVariant)) return false;
                    if (!PushAsV128(pred.FalseValue.Resolve(), laneVariant)) return false;
                    EmitGetLocal(pred.Condition.Resolve());                           // the v128 mask (a vectorized compare)
                    WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.V128Bitselect);
                    WasmModuleBuilder.EmitLocalSet(Code, target);
                    _simdV128Values.Add(pred);
                    return true;
                }
                case Store st:
                {
                    var storeVal = st.Value.Resolve();
                    if (ClassOf(storeVal.Type) == LaneClass.None) return false;
                    var tgt = st.Target.Resolve();
                    if (tgt is LoadElementAddress tlea && IsGatherLEA(tlea))
                    {
                        // SCATTER: o[idx[i]] = value. wasm SIMD has no scatter — store lane-by-lane:
                        // for each lane, addr = base + extract(indexV128, lane)*elemSize; extract the value
                        // lane; scalar store. (Unconditional — every lane stores. Masked/conditional scatter
                        // is a later, Stage-3b masked-store increment.)
                        var baseAddr = tlea.Source.Resolve();
                        var indexV = tlea.Offset.Resolve();           // loaded index (v128 of 4 indices)
                        if (!_simdV128Values.Contains(indexV)) return false;
                        if (!PushAsV128(storeVal, laneVariant)) return false; // value as v128 (or splat)
                        var valTmp = AllocateNewLocal(WasmOpCodes.V128);
                        WasmModuleBuilder.EmitLocalSet(Code, valTmp);
                        bool isF32s = ClassOf(storeVal.Type) == LaneClass.F32x4;
                        byte storeOp = isF32s ? WasmOpCodes.F32Store : WasmOpCodes.I32Store;
                        uint extractOp = isF32s ? WasmOpCodes.F32x4ExtractLane : WasmOpCodes.I32x4ExtractLane;
                        for (byte lane = 0; lane < 4; lane++)
                        {
                            EmitGetLocal(baseAddr);                   // i32 base ptr
                            EmitGetLocal(indexV);                     // v128 indices
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.I32x4ExtractLane, lane);
                            WasmModuleBuilder.EmitI32Const(Code, 4);  // elemSize (f32/i32 = 4)
                            Code.Add(WasmOpCodes.I32Mul);
                            Code.Add(WasmOpCodes.I32Add);             // byte address
                            WasmModuleBuilder.EmitLocalGet(Code, valTmp); // value v128
                            WasmModuleBuilder.EmitSimdLane(Code, extractOp, lane); // scalar value of this lane
                            WasmModuleBuilder.EmitStore(Code, storeOp, 2, 0); // scalar store (addr, value)
                        }
                        _simdV128StoreCount++;
                        return true;
                    }
                    EmitGetLocal(tgt);                                 // scalar lane-base byte address
                    if (!PushAsV128(storeVal, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimdMem(Code, WasmOpCodes.V128Store, 2, 0);
                    _simdV128StoreCount++;                             // real per-lane vector work emitted
                    return true;
                }
                default:
                    return false;
            }
        }

        /// <summary>Pushes <paramref name="op"/> onto the stack as a v128. A lane-VARIANT value must
        /// already be a real v128 local (a Load/arith result tracked in <see cref="_simdV128Values"/>) —
        /// if it is lane-variant but NOT such a local (the per-lane index used as data), we cannot
        /// broadcast it correctly in the 4-lane model, so bail. A lane-INVARIANT scalar is loaded and
        /// splatted (f32x4.splat / i32x4.splat) to all four lanes.</summary>
        private bool PushAsV128(Value op, HashSet<Value> laneVariant)
        {
            var cls = ClassOf(op.Type);
            if (cls == LaneClass.None) return false;
            if (laneVariant.Contains(op))
            {
                if (!_simdV128Values.Contains(op)) return false;       // index-as-data etc. ⇒ scalar fallback
                EmitGetLocal(op);                                      // already a v128 local
                return true;
            }
            // A uniform 64-bit scalar (an i64 / f64 local, e.g. a view's Length) has no 4-lane splat: i32x4.splat of an i64
            // local made an invalid module ("i32x4.splat[0] expected type i32, found local.get of type i64":
            // SubViewLength_HostSubViewAtAnyOffset_ReadsItsOwnLength on Wasm, the 5.4.28 sweep). Scalar fallback.
            if (cls != LaneClass.F32x4 && cls != LaneClass.I32x4) return false;
            EmitGetLocal(op);                                          // uniform scalar
            WasmModuleBuilder.EmitSimd(Code, cls == LaneClass.F32x4 ? WasmOpCodes.F32x4Splat : WasmOpCodes.I32x4Splat);
            return true;
        }

        /// <summary>Emits a lane-VARIANT 2-lane (f64x2) value via DOUBLE-PUMPING: the by-4 dispatch's 4
        /// thread-ids span two f64x2 v128s (lo = lanes 0,1; hi = lanes 2,3), so each op runs twice. The lo
        /// half uses the value's usual local; the hi half a parallel local in <see cref="_simdHiLocal"/>.
        /// Handles unit-stride Load / f64x2 arithmetic / unit-stride Store. Anything else (gather/scatter/
        /// convert/compare for f64) ⇒ bail. The unit-stride lane-base LEA already uses elemSize 8, so the
        /// two v128 loads/stores at byte offsets 0 and 16 cover f64[i..i+3].</summary>
        private bool Emit2LaneValue(Value v, HashSet<Value> laneVariant)
        {
            switch (v)
            {
                case Load ld:
                {
                    if (ld.Source.Resolve() is LoadElementAddress glea && IsGatherLEA(glea))
                    {
                        // 2-lane GATHER: src[idx[i]] for f64/i64. Index is i32x4 (4 lanes); the result spans
                        // two v128s (lo = global lanes 0,1; hi = 2,3). Per global lane: addr = base +
                        // extract_i32x4(idx)*8; scalar f64/i64 load; replace into the right half.
                        var gbase = glea.Source.Resolve();
                        var gindex = glea.Offset.Resolve();
                        if (!_simdV128Values.Contains(gindex)) return false;
                        bool gf64 = ClassOf(ld.Type) == LaneClass.F64x2;
                        byte gLoadOp = gf64 ? WasmOpCodes.F64Load : WasmOpCodes.I64Load;
                        uint gRepl = gf64 ? WasmOpCodes.F64x2ReplaceLane : WasmOpCodes.I64x2ReplaceLane;
                        var glo = AllocateLocal(ld, WasmOpCodes.V128);
                        var ghi = AllocateNewLocal(WasmOpCodes.V128);
                        for (byte half = 0; half < 2; half++) // lo: global lanes 0,1
                        {
                            WasmModuleBuilder.EmitLocalGet(Code, glo);
                            EmitGetLocal(gbase); EmitGetLocal(gindex);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.I32x4ExtractLane, half);
                            WasmModuleBuilder.EmitI32Const(Code, 8); Code.Add(WasmOpCodes.I32Mul); Code.Add(WasmOpCodes.I32Add);
                            WasmModuleBuilder.EmitLoad(Code, gLoadOp, 3, 0);
                            WasmModuleBuilder.EmitSimdLane(Code, gRepl, half);
                            WasmModuleBuilder.EmitLocalSet(Code, glo);
                        }
                        for (byte half = 0; half < 2; half++) // hi: global lanes 2,3
                        {
                            WasmModuleBuilder.EmitLocalGet(Code, ghi);
                            EmitGetLocal(gbase); EmitGetLocal(gindex);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.I32x4ExtractLane, (byte)(half + 2));
                            WasmModuleBuilder.EmitI32Const(Code, 8); Code.Add(WasmOpCodes.I32Mul); Code.Add(WasmOpCodes.I32Add);
                            WasmModuleBuilder.EmitLoad(Code, gLoadOp, 3, 0);
                            WasmModuleBuilder.EmitSimdLane(Code, gRepl, half);
                            WasmModuleBuilder.EmitLocalSet(Code, ghi);
                        }
                        _simdHiLocal[ld] = ghi; _simdV128Values.Add(ld);
                        return true;
                    }
                    var lo = AllocateLocal(ld, WasmOpCodes.V128);
                    EmitGetLocal(ld.Source.Resolve());
                    WasmModuleBuilder.EmitSimdMem(Code, WasmOpCodes.V128Load, 3, 0);  // lanes 0,1 (align 8)
                    WasmModuleBuilder.EmitLocalSet(Code, lo);
                    var hi = AllocateNewLocal(WasmOpCodes.V128);
                    EmitGetLocal(ld.Source.Resolve());
                    WasmModuleBuilder.EmitSimdMem(Code, WasmOpCodes.V128Load, 3, 16); // lanes 2,3 (offset 16)
                    WasmModuleBuilder.EmitLocalSet(Code, hi);
                    _simdHiLocal[ld] = hi; _simdV128Values.Add(ld);
                    return true;
                }
                case BinaryArithmeticValue ba:
                {
                    uint op = MapBinary(ba);
                    if (op == 0) return false;
                    var left = ba.Left.Resolve(); var right = ba.Right.Resolve();
                    var lo = AllocateLocal(ba, WasmOpCodes.V128);
                    if (!Push2Lane(left, false, laneVariant)) return false;
                    if (!Push2Lane(right, false, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);
                    WasmModuleBuilder.EmitLocalSet(Code, lo);
                    var hi = AllocateNewLocal(WasmOpCodes.V128);
                    if (!Push2Lane(left, true, laneVariant)) return false;
                    if (!Push2Lane(right, true, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);
                    WasmModuleBuilder.EmitLocalSet(Code, hi);
                    _simdHiLocal[ba] = hi; _simdV128Values.Add(ba);
                    return true;
                }
                case UnaryArithmeticValue ua:
                {
                    uint op = MapUnary(ua);
                    var src = ua.Value.Resolve();
                    if (op == 0 && ClassOf(ua.Type) == LaneClass.F64x2)
                    {
                        // f64 rcp/rsqrt: native f64x2.div per half (1/x, 1/sqrt x). Bit-exact cross-mode.
                        if (ua.Kind == UnaryArithmeticKind.RcpF || ua.Kind == UnaryArithmeticKind.RsqrtF)
                        {
                            var lo0 = AllocateLocal(ua, WasmOpCodes.V128);
                            var hi0 = AllocateNewLocal(WasmOpCodes.V128);
                            for (int h = 0; h < 2; h++)
                            {
                                WasmModuleBuilder.EmitF64Const(Code, 1.0);
                                WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F64x2Splat);
                                if (!Push2Lane(src, h == 1, laneVariant)) return false;
                                if (ua.Kind == UnaryArithmeticKind.RsqrtF) WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F64x2Sqrt);
                                WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F64x2Div);
                                WasmModuleBuilder.EmitLocalSet(Code, h == 0 ? lo0 : hi0);
                            }
                            _simdHiLocal[ua] = hi0; _simdV128Values.Add(ua);
                            return true;
                        }
                        // f64 transcendental: PER-LANE via the same Math import (f64->f64, NO promote/demote).
                        string mname = PerLaneMathImport(ua.Kind);
                        if (mname == null || !MathImports.TryGetValue(mname, out var fidx)) return false;
                        var lo = AllocateLocal(ua, WasmOpCodes.V128);
                        var hi = AllocateNewLocal(WasmOpCodes.V128);
                        var srcLo = AllocateNewLocal(WasmOpCodes.V128);
                        if (!Push2Lane(src, false, laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, srcLo);
                        var srcHi = AllocateNewLocal(WasmOpCodes.V128);
                        if (!Push2Lane(src, true, laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, srcHi);
                        WasmModuleBuilder.EmitLocalGet(Code, srcLo); WasmModuleBuilder.EmitLocalSet(Code, lo);
                        WasmModuleBuilder.EmitLocalGet(Code, srcHi); WasmModuleBuilder.EmitLocalSet(Code, hi);
                        for (int h = 0; h < 2; h++)
                        {
                            uint dst = h == 0 ? lo : hi, srcH = h == 0 ? srcLo : srcHi;
                            for (byte lane = 0; lane < 2; lane++)
                            {
                                WasmModuleBuilder.EmitLocalGet(Code, dst);
                                WasmModuleBuilder.EmitLocalGet(Code, srcH);
                                WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F64x2ExtractLane, lane);
                                WasmModuleBuilder.EmitCall(Code, fidx);
                                if (ua.Kind == UnaryArithmeticKind.Log10F) { WasmModuleBuilder.EmitF64Const(Code, 2.302585092994046); Code.Add(WasmOpCodes.F64Div); }
                                WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F64x2ReplaceLane, lane);
                                WasmModuleBuilder.EmitLocalSet(Code, dst);
                            }
                        }
                        _simdHiLocal[ua] = hi; _simdV128Values.Add(ua);
                        return true;
                    }
                    if (op == 0) return false;
                    var loN = AllocateLocal(ua, WasmOpCodes.V128);
                    if (!Push2Lane(src, false, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);
                    WasmModuleBuilder.EmitLocalSet(Code, loN);
                    var hiN = AllocateNewLocal(WasmOpCodes.V128);
                    if (!Push2Lane(src, true, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);
                    WasmModuleBuilder.EmitLocalSet(Code, hiN);
                    _simdHiLocal[ua] = hiN; _simdV128Values.Add(ua);
                    return true;
                }
                case CompareValue cmp:
                {
                    // 2-lane compare → a per-64-bit-lane MASK (lo+hi v128), consumed by a 2-lane diamond's
                    // bitselect. The result's IR type is i32 (bool), but the operands are f64/i64 (2-lane).
                    uint op = MapCompare(cmp);
                    if (op == 0) return false;
                    var cl = cmp.Left.Resolve(); var cr = cmp.Right.Resolve();
                    var lo = AllocateLocal(cmp, WasmOpCodes.V128);
                    if (!Push2Lane(cl, false, laneVariant)) return false;
                    if (!Push2Lane(cr, false, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);
                    WasmModuleBuilder.EmitLocalSet(Code, lo);
                    var hi = AllocateNewLocal(WasmOpCodes.V128);
                    if (!Push2Lane(cl, true, laneVariant)) return false;
                    if (!Push2Lane(cr, true, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimd(Code, op);
                    WasmModuleBuilder.EmitLocalSet(Code, hi);
                    _simdHiLocal[cmp] = hi; _simdV128Values.Add(cmp);
                    return true;
                }
                case Store st:
                {
                    var sv = st.Value.Resolve();
                    if (!Is2Lane(ClassOf(sv.Type))) return false;
                    var tgt = st.Target.Resolve();
                    if (tgt is LoadElementAddress tlea && IsGatherLEA(tlea))
                    {
                        // 2-lane SCATTER: o[idx[i]] = v for f64/i64. Per global lane: addr = base +
                        // extract_i32x4(idx)*8; extract the value lane (from lo for 0,1 / hi for 2,3); scalar store.
                        var sbase = tlea.Source.Resolve();
                        var sindex = tlea.Offset.Resolve();
                        if (!_simdV128Values.Contains(sindex)) return false;
                        bool sf64 = ClassOf(sv.Type) == LaneClass.F64x2;
                        byte sStoreOp = sf64 ? WasmOpCodes.F64Store : WasmOpCodes.I64Store;
                        uint sExtract = sf64 ? WasmOpCodes.F64x2ExtractLane : WasmOpCodes.I64x2ExtractLane;
                        var svLo = AllocateNewLocal(WasmOpCodes.V128);
                        if (!Push2Lane(sv, false, laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, svLo);
                        var svHi = AllocateNewLocal(WasmOpCodes.V128);
                        if (!Push2Lane(sv, true, laneVariant)) return false; WasmModuleBuilder.EmitLocalSet(Code, svHi);
                        for (byte g = 0; g < 4; g++)
                        {
                            EmitGetLocal(sbase); EmitGetLocal(sindex);
                            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.I32x4ExtractLane, g);
                            WasmModuleBuilder.EmitI32Const(Code, 8); Code.Add(WasmOpCodes.I32Mul); Code.Add(WasmOpCodes.I32Add); // addr
                            WasmModuleBuilder.EmitLocalGet(Code, g < 2 ? svLo : svHi);
                            WasmModuleBuilder.EmitSimdLane(Code, sExtract, (byte)(g & 1)); // lane within the half
                            WasmModuleBuilder.EmitStore(Code, sStoreOp, 3, 0);
                        }
                        _simdV128StoreCount++;
                        return true;
                    }
                    EmitGetLocal(tgt);
                    if (!Push2Lane(sv, false, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimdMem(Code, WasmOpCodes.V128Store, 3, 0);  // lanes 0,1
                    EmitGetLocal(tgt);
                    if (!Push2Lane(sv, true, laneVariant)) return false;
                    WasmModuleBuilder.EmitSimdMem(Code, WasmOpCodes.V128Store, 3, 16); // lanes 2,3
                    _simdV128StoreCount++;
                    return true;
                }
                default:
                    return false;
            }
        }

        /// <summary>Pushes the lo (lanes 0,1) or hi (lanes 2,3) half of a 2-lane value as a v128. A
        /// lane-variant value uses its lo local / its <see cref="_simdHiLocal"/> hi local; a uniform scalar
        /// is f64x2.splat'd to BOTH halves. Bails if a lane-variant value lacks a materialized v128.</summary>
        private bool Push2Lane(Value op, bool hi, HashSet<Value> laneVariant)
        {
            if (!Is2Lane(ClassOf(op.Type))) return false;
            if (laneVariant.Contains(op))
            {
                if (!_simdV128Values.Contains(op)) return false;
                if (hi)
                {
                    if (!_simdHiLocal.TryGetValue(op, out var hiLocal)) return false;
                    WasmModuleBuilder.EmitLocalGet(Code, hiLocal);
                }
                else EmitGetLocal(op); // lo = the value's main local
                return true;
            }
            EmitGetLocal(op);                                            // uniform scalar (f64/i64)
            WasmModuleBuilder.EmitSimd(Code, ClassOf(op.Type) == LaneClass.I64x2
                ? WasmOpCodes.I64x2Splat : WasmOpCodes.F64x2Splat);      // broadcast to both lanes
            return true;
        }

        /// <summary>Maps a binary arithmetic value to its f32x4/i32x4 opcode, or 0 if unsupported in 3a.
        /// Integer Min/Max pick the signed/unsigned variant from <see cref="ArithmeticFlags.Unsigned"/>;
        /// And/Or/Xor are the whole-vector v128 bitwise ops. Div/Rem (no SIMD int divide) and shifts
        /// (their count operand is a scalar i32, not a lane — a later increment) return 0 ⇒ scalar.</summary>
        private static uint MapBinary(BinaryArithmeticValue v)
        {
            var cls = ClassOf(v.Type);
            bool u = (v.Flags & ArithmeticFlags.Unsigned) == ArithmeticFlags.Unsigned;
            if (cls == LaneClass.F32x4)
                return v.Kind switch
                {
                    BinaryArithmeticKind.Add => WasmOpCodes.F32x4Add,
                    BinaryArithmeticKind.Sub => WasmOpCodes.F32x4Sub,
                    BinaryArithmeticKind.Mul => WasmOpCodes.F32x4Mul,
                    BinaryArithmeticKind.Div => WasmOpCodes.F32x4Div,
                    BinaryArithmeticKind.Min => WasmOpCodes.F32x4Min,
                    BinaryArithmeticKind.Max => WasmOpCodes.F32x4Max,
                    _ => 0u,
                };
            if (cls == LaneClass.I32x4)
                return v.Kind switch
                {
                    BinaryArithmeticKind.Add => WasmOpCodes.I32x4Add,
                    BinaryArithmeticKind.Sub => WasmOpCodes.I32x4Sub,
                    BinaryArithmeticKind.Mul => WasmOpCodes.I32x4Mul,
                    BinaryArithmeticKind.And => WasmOpCodes.V128And,
                    BinaryArithmeticKind.Or => WasmOpCodes.V128Or,
                    BinaryArithmeticKind.Xor => WasmOpCodes.V128Xor,
                    BinaryArithmeticKind.Min => u ? WasmOpCodes.I32x4MinU : WasmOpCodes.I32x4MinS,
                    BinaryArithmeticKind.Max => u ? WasmOpCodes.I32x4MaxU : WasmOpCodes.I32x4MaxS,
                    // Shl/Shr recognized here (emittable) but EMITTED by the shift-intercept in EmitSimdValue
                    // (their count is a scalar i32, not a v128 lane). Returned opcode is just for recognition.
                    BinaryArithmeticKind.Shl => WasmOpCodes.I32x4Shl,
                    BinaryArithmeticKind.Shr => u ? WasmOpCodes.I32x4ShrU : WasmOpCodes.I32x4ShrS,
                    _ => 0u, // Div/Rem (no SIMD int divide) ⇒ scalar fallback
                };
            if (cls == LaneClass.F64x2) // double-pumped (2 v128s/value); emitted by Emit2LaneValue
                return v.Kind switch
                {
                    BinaryArithmeticKind.Add => WasmOpCodes.F64x2Add,
                    BinaryArithmeticKind.Sub => WasmOpCodes.F64x2Sub,
                    BinaryArithmeticKind.Mul => WasmOpCodes.F64x2Mul,
                    BinaryArithmeticKind.Div => WasmOpCodes.F64x2Div,
                    BinaryArithmeticKind.Min => WasmOpCodes.F64x2Min,
                    BinaryArithmeticKind.Max => WasmOpCodes.F64x2Max,
                    _ => 0u,
                };
            if (cls == LaneClass.I64x2) // double-pumped; and/or/xor are whole-vector (per-half bitwise)
                return v.Kind switch
                {
                    BinaryArithmeticKind.Add => WasmOpCodes.I64x2Add,
                    BinaryArithmeticKind.Sub => WasmOpCodes.I64x2Sub,
                    BinaryArithmeticKind.Mul => WasmOpCodes.I64x2Mul,
                    BinaryArithmeticKind.And => WasmOpCodes.V128And,
                    BinaryArithmeticKind.Or => WasmOpCodes.V128Or,
                    BinaryArithmeticKind.Xor => WasmOpCodes.V128Xor,
                    _ => 0u, // no SIMD i64 min/max/div; shifts (scalar count) ⇒ scalar
                };
            return 0u;
        }

        /// <summary>Maps a unary arithmetic value to its f32x4/i32x4 opcode, or 0 if unsupported in 3a.</summary>
        /// <summary>The JS Math import name for a transcendental/trig unary kind (matches the scalar
        /// WasmCodeGenerator mapping), or null if the kind is not an import-based math op. Used by the SIMD
        /// per-lane fallback (wasm SIMD has no transcendentals). Log10F reuses "log" with a /ln(10) adjust.</summary>
        private static string PerLaneMathImport(UnaryArithmeticKind kind) => kind switch
        {
            UnaryArithmeticKind.SinF => "sin",
            UnaryArithmeticKind.CosF => "cos",
            UnaryArithmeticKind.TanF => "tan",
            UnaryArithmeticKind.AsinF => "asin",
            UnaryArithmeticKind.AcosF => "acos",
            UnaryArithmeticKind.AtanF => "atan",
            UnaryArithmeticKind.SinhF => "sinh",
            UnaryArithmeticKind.CoshF => "cosh",
            UnaryArithmeticKind.TanhF => "tanh",
            UnaryArithmeticKind.ExpF => "exp",
            UnaryArithmeticKind.Exp2F => "exp2",
            UnaryArithmeticKind.LogF => "log",
            UnaryArithmeticKind.Log2F => "log2",
            UnaryArithmeticKind.Log10F => "log",
            _ => null,
        };

        /// <summary>True if a unary is SIMD-emittable: a mapped v128 op, OR (f32x4) a per-lane transcendental
        /// fallback, OR (f32x4) native rcp/rsqrt (1/x, 1/sqrt(x) as f32x4.div sequences).</summary>
        private static bool SimdUnaryOk(UnaryArithmeticValue ua) =>
            MapUnary(ua) != 0
            || ((ClassOf(ua.Type) == LaneClass.F32x4 || ClassOf(ua.Type) == LaneClass.F64x2)
                && (PerLaneMathImport(ua.Kind) != null
                    || ua.Kind == UnaryArithmeticKind.RcpF || ua.Kind == UnaryArithmeticKind.RsqrtF));

        /// <summary>The JS Math import name for a binary transcendental kind (pow/atan2, and "log" for the
        /// log_b = log(a)/log(b) form), or null. Used by the SIMD per-lane binary-math fallback (f32x4).</summary>
        private static string PerLaneBinaryMathName(BinaryArithmeticKind kind) => kind switch
        {
            BinaryArithmeticKind.PowF => "pow",
            BinaryArithmeticKind.Atan2F => "atan2",
            BinaryArithmeticKind.BinaryLogF => "log",
            _ => null,
        };

        /// <summary>True if a binary is SIMD-emittable: a mapped v128 op (incl. shifts, emitted by the
        /// shift-intercept), OR (f32x4) a per-lane pow/atan2/log_b fallback (wasm SIMD has no such ops).</summary>
        private static bool SimdBinaryOk(BinaryArithmeticValue ba) =>
            MapBinary(ba) != 0
            || (ClassOf(ba.Type) == LaneClass.F32x4 && PerLaneBinaryMathName(ba.Kind) != null);

        private static uint MapUnary(UnaryArithmeticValue v)
        {
            var cls = ClassOf(v.Type);
            if (cls == LaneClass.F32x4)
                return v.Kind switch
                {
                    UnaryArithmeticKind.Neg => WasmOpCodes.F32x4Neg,
                    UnaryArithmeticKind.Abs => WasmOpCodes.F32x4Abs,
                    UnaryArithmeticKind.SqrtF => WasmOpCodes.F32x4Sqrt,   // IEEE sqrt — bit-identical to scalar f32.sqrt
                    UnaryArithmeticKind.FloorF => WasmOpCodes.F32x4Floor, // IEEE round-to-integral (toward -inf)
                    UnaryArithmeticKind.CeilingF => WasmOpCodes.F32x4Ceil,// IEEE round-to-integral (toward +inf)
                    _ => 0u, // transcendentals (sin/exp/…) are a later increment (need lane-wise math calls)
                };
            if (cls == LaneClass.I32x4)
                return v.Kind switch
                {
                    UnaryArithmeticKind.Neg => WasmOpCodes.I32x4Neg,
                    UnaryArithmeticKind.Abs => WasmOpCodes.I32x4Abs,
                    UnaryArithmeticKind.Not => WasmOpCodes.V128Not, // whole-vector bitwise not
                    _ => 0u,
                };
            if (cls == LaneClass.F64x2) // double-pumped; emitted by Emit2LaneValue
                return v.Kind switch
                {
                    UnaryArithmeticKind.Neg => WasmOpCodes.F64x2Neg,
                    UnaryArithmeticKind.Abs => WasmOpCodes.F64x2Abs,
                    UnaryArithmeticKind.SqrtF => WasmOpCodes.F64x2Sqrt,
                    _ => 0u,
                };
            if (cls == LaneClass.I64x2) // double-pumped
                return v.Kind switch
                {
                    UnaryArithmeticKind.Neg => WasmOpCodes.I64x2Neg,
                    UnaryArithmeticKind.Not => WasmOpCodes.V128Not, // whole-vector bitwise not
                    _ => 0u, // no i64x2 abs
                };
            return 0u;
        }

        /// <summary>Maps a 4-lane lane conversion to its v128 opcode, or 0 if unsupported in 3a.
        /// Only i32x4 → f32x4 (signed/unsigned) is supported: it rounds identically to the scalar
        /// <c>f32.convert_i32_s/_u</c>, so it is cross-mode EXACT. The reverse (f32 → i32) is NOT
        /// vectorized — wasm core SIMD only offers the SATURATING <c>trunc_sat</c>, but the scalar path
        /// traps (non-saturating), so they diverge on overflow/NaN (cross-mode determinism). Same-width
        /// only (4-lane↔4-lane); i32/f32 ↔ i64/f64 (4↔2 lane) is a later increment.</summary>
        private static uint MapConvert(ConvertValue cv)
        {
            var srcCls = ClassOf(cv.Value.Resolve().Type);
            var dstCls = ClassOf(cv.Type);
            if (srcCls == LaneClass.I32x4 && dstCls == LaneClass.F32x4)
                return (cv.Flags & ConvertFlags.SourceUnsigned) == ConvertFlags.SourceUnsigned
                    ? WasmOpCodes.F32x4ConvertI32x4U
                    : WasmOpCodes.F32x4ConvertI32x4S;
            return 0u;
        }

        /// <summary>Maps a comparison to its f32x4/i32x4 lane-compare opcode (result = per-lane all-ones/
        /// all-zeros MASK for <c>v128.bitselect</c>), or 0 if unsupported in 3a. Lane class is taken from
        /// the OPERANDS (the result is a boolean). i32 picks signed/unsigned from IsUnsignedOrUnordered.</summary>
        private static uint MapCompare(CompareValue cv)
        {
            var cls = ClassOf(cv.Left.Resolve().Type);
            if (cls == LaneClass.F32x4)
                return cv.Kind switch
                {
                    CompareKind.Equal => WasmOpCodes.F32x4Eq,
                    CompareKind.NotEqual => WasmOpCodes.F32x4Ne,
                    CompareKind.LessThan => WasmOpCodes.F32x4Lt,
                    CompareKind.LessEqual => WasmOpCodes.F32x4Le,
                    CompareKind.GreaterThan => WasmOpCodes.F32x4Gt,
                    CompareKind.GreaterEqual => WasmOpCodes.F32x4Ge,
                    _ => 0u,
                };
            if (cls == LaneClass.I32x4)
            {
                bool u = cv.IsUnsignedOrUnordered;
                return cv.Kind switch
                {
                    CompareKind.Equal => WasmOpCodes.I32x4Eq,
                    CompareKind.NotEqual => WasmOpCodes.I32x4Ne,
                    CompareKind.LessThan => u ? WasmOpCodes.I32x4LtU : WasmOpCodes.I32x4LtS,
                    CompareKind.LessEqual => u ? WasmOpCodes.I32x4LeU : WasmOpCodes.I32x4LeS,
                    CompareKind.GreaterThan => u ? WasmOpCodes.I32x4GtU : WasmOpCodes.I32x4GtS,
                    CompareKind.GreaterEqual => u ? WasmOpCodes.I32x4GeU : WasmOpCodes.I32x4GeS,
                    _ => 0u,
                };
            }
            if (cls == LaneClass.F64x2) // 2-lane mask (used by 2-lane diamonds)
                return cv.Kind switch
                {
                    CompareKind.Equal => WasmOpCodes.F64x2Eq,
                    CompareKind.NotEqual => WasmOpCodes.F64x2Ne,
                    CompareKind.LessThan => WasmOpCodes.F64x2Lt,
                    CompareKind.LessEqual => WasmOpCodes.F64x2Le,
                    CompareKind.GreaterThan => WasmOpCodes.F64x2Gt,
                    CompareKind.GreaterEqual => WasmOpCodes.F64x2Ge,
                    _ => 0u,
                };
            if (cls == LaneClass.I64x2) // core SIMD has only SIGNED i64x2 compares
                return cv.IsUnsignedOrUnordered ? 0u : cv.Kind switch
                {
                    CompareKind.Equal => WasmOpCodes.I64x2Eq,
                    CompareKind.NotEqual => WasmOpCodes.I64x2Ne,
                    CompareKind.LessThan => WasmOpCodes.I64x2LtS,
                    CompareKind.LessEqual => WasmOpCodes.I64x2LeS,
                    CompareKind.GreaterThan => WasmOpCodes.I64x2GtS,
                    CompareKind.GreaterEqual => WasmOpCodes.I64x2GeS,
                    _ => 0u,
                };
            return 0u;
        }

        /// <summary>
        /// True if a lane-variant load/store through <paramref name="address"/> can be emitted as a vector
        /// access: the address must be a <see cref="LoadElementAddress"/> with a lane-INVARIANT base whose
        /// element size equals the lane width of <paramref name="laneType"/>, and whose offset is either the
        /// 1D thread index plus a lane-invariant term (4 consecutive elements -> one v128 load/store) or a
        /// loaded index (gather/scatter, done lane by lane).
        /// </summary>
        /// <remarks>
        /// 🔴 The emitter used to ASSUME every lane-variant address was unit-stride ("verified numerically
        /// by the CPU-oracle gate") and never checked it. Anything else was silently wrong once a worker ran
        /// 4+ consecutive items: an f32 field of a struct array (8-byte stride) loaded Key0,Value0,Key1,Value1
        /// as four keys; <c>dest[pos]</c> / out-parameter locals wrote the wrong slots. Surfaced 2026-09-28
        /// when small dispatches first ran on ONE worker (WasmStruct*DiagTest, ShortCircuit_SharedBlockPhi,
        /// NoHelperOutLikeAlloca - all green with SIMD forced off); any large dispatch of such a kernel was
        /// already wrong. A 2D/3D index is never unit: y*width+x is contiguous only if width is the grid
        /// width, which the IR cannot prove.
        /// </remarks>
        private bool IsVectorAccessAddress(Value address, TypeNode laneType, HashSet<Value> laneVariant)
        {
            if (address is not LoadElementAddress lea)
                return false;
            if (lea.Type is not AddressSpaceType at || at.ElementType.Size != laneType.Size)
                return false;
            if (laneVariant.Contains(lea.Source.Resolve()))
                return false;
            return IsGatherLEA(lea) || IsUnitIndex(lea.Offset.Resolve(), laneVariant, 0);
        }

        /// <summary>
        /// True if <paramref name="v"/> is the 1D thread index plus/minus lane-invariant terms (through
        /// integer conversions), i.e. consecutive lanes address consecutive elements.
        /// </summary>
        private bool IsUnitIndex(Value v, HashSet<Value> laneVariant, int depth)
        {
            if (depth > 16 || _indexParam is null || _indexParam.Type is not PrimitiveType)
                return false;
            if (ReferenceEquals(v, _indexParam))
                return true;
            switch (v)
            {
                case ConvertValue cv:
                    return !global::ILGPU.Util.TypeExtensions.IsFloat(cv.SourceType) && !global::ILGPU.Util.TypeExtensions.IsFloat(cv.TargetType)
                        && IsUnitIndex(cv.Value.Resolve(), laneVariant, depth + 1);
                case BinaryArithmeticValue ba when ba.Kind == BinaryArithmeticKind.Add:
                {
                    var l = ba.Left.Resolve();
                    var r = ba.Right.Resolve();
                    return (IsUnitIndex(l, laneVariant, depth + 1) && !laneVariant.Contains(r))
                        || (IsUnitIndex(r, laneVariant, depth + 1) && !laneVariant.Contains(l));
                }
                case BinaryArithmeticValue ba when ba.Kind == BinaryArithmeticKind.Sub:
                    return IsUnitIndex(ba.Left.Resolve(), laneVariant, depth + 1)
                        && !laneVariant.Contains(ba.Right.Resolve());
                default:
                    return false;
            }
        }

        /// <summary>True if <paramref name="lea"/> is a GATHER address: its element offset is a loaded
        /// value (e.g. <c>src[idx[i]]</c>), not the linear thread index. Unit-stride addresses use the
        /// index Parameter directly; a gather indexes by data, so the 4 lanes hit 4 unrelated addresses.</summary>
        private static bool IsGatherLEA(LoadElementAddress lea) => lea.Offset.Resolve() is Load;

        /// <summary>True if <paramref name="ld"/> is a gather load (its source address is a gather LEA).
        /// Emitted as 4× (extract index lane → scalar load → replace lane) since wasm SIMD has no gather.</summary>
        private static bool IsGatherLoad(Load ld) => ld.Source.Resolve() is LoadElementAddress lea && IsGatherLEA(lea);

        /// <summary>A lane-variant Predicate (select) is vectorizable iff its CONDITION is a lane-variant
        /// comparison we can emit as a v128 mask, and both selected values are a 4-lane class. (A uniform
        /// condition would need a typed v128 select — deferred.)</summary>
        private bool IsVectorizablePredicate(Predicate p, HashSet<Value> laneVariant)
        {
            if (ClassOf(p.Type) == LaneClass.None) return false;
            var cond = p.Condition.Resolve();
            return cond is CompareValue cc && laneVariant.Contains(cc) && MapCompare(cc) != 0;
        }
    }
}
