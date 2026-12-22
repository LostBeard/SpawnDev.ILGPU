// ---------------------------------------------------------------------------------------
//                                  SpawnDev.ILGPU.WebGPU
//                         Copyright (c) 2024 SpawnDev Project
//
// File: WGSLKernelFunctionGenerator.cs
// Force Update
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Backends.EntryPoints;
using global::ILGPU.IR;
using global::ILGPU.IR.Analyses;
using global::ILGPU.IR.Analyses.ControlFlowDirection;
using global::ILGPU.IR.Analyses.TraversalOrders;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;
using System.Linq;
using System.Text;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    internal sealed partial class WGSLKernelFunctionGenerator : WGSLCodeGenerator
    {
        #region Pre-compiled Regex Patterns

        // SOURCE-GENERATED ([GeneratedRegex]), not RegexOptions.Compiled: Compiled needs Reflection.Emit, which browser
        // WebAssembly does not have, so those patterns ran on the regex INTERPRETER. MEASURED 2026-10-04 (cold Anaglyphohol
        // start, AOT, CPU profile): ~80 ms of the 937 ms the page spent compiling kernels was interpreted Regex.Replace.
        // The generated matchers are plain C# - AOT-compiled with the rest of the app, same semantics.

        // Let-to-var hoisting for inlined helper functions (matches v_N and v_N_suffix names)
        private static readonly System.Text.RegularExpressions.Regex s_inlineLetPattern = InlineLetPattern();
        [System.Text.RegularExpressions.GeneratedRegex(@"^(\s*)let\s+(v_\d+(?:_\w+)?)\s*=\s*(.+);",
            System.Text.RegularExpressions.RegexOptions.Multiline)]
        private static partial System.Text.RegularExpressions.Regex InlineLetPattern();

        // Var declaration hoisting to function scope
        private static readonly System.Text.RegularExpressions.Regex s_varHoistPattern = VarHoistPattern();
        [System.Text.RegularExpressions.GeneratedRegex(@"^(\s*)var\s+(v_\d+\w*)\s*:\s*([^;=]+?)\s*(?:=\s*(.+?))?\s*;\s*$",
            System.Text.RegularExpressions.RegexOptions.Multiline)]
        private static partial System.Text.RegularExpressions.Regex VarHoistPattern();

        // "var v_N : type;" declarations (the declared-type map)
        [System.Text.RegularExpressions.GeneratedRegex(@"\bvar\s+(v_\w+)\s*:\s*([\w<>]+)\s*;")]
        private static partial System.Text.RegularExpressions.Regex VarDeclPattern();

        // the name a "let name =" line declares
        [System.Text.RegularExpressions.GeneratedRegex(@"^\s*let\s+(\w+)\s*=")]
        private static partial System.Text.RegularExpressions.Regex LetNamePattern();

        // "v_N = expr;" assignments
        [System.Text.RegularExpressions.GeneratedRegex(@"(?m)^\s*(v_\w+)\s*=\s*([^;]+);")]
        private static partial System.Text.RegularExpressions.Regex AssignPattern();

        // "var v_N : type" declarations, with or without an initializer (group 1 = name, group 2 set when the type is an array)
        [System.Text.RegularExpressions.GeneratedRegex(@"\bvar\s+(v_\w+)\s*:\s*(array<)?")]
        private static partial System.Text.RegularExpressions.Regex VarDeclAnyPattern();

        // "let v_N = &...;" pointer-alias bindings (group 1 = name, group 2 = the &-expression)
        [System.Text.RegularExpressions.GeneratedRegex(@"(?m)^\s*let\s+(v_\w+)\s*=\s*(&[^;]+);")]
        private static partial System.Text.RegularExpressions.Regex PointerLetPattern();

        #endregion

        #region Instance

        private HashSet<int> _atomicParameters = new HashSet<int>();
        // Subset of _atomicParameters where the element type is float (f32/f16).
        // WGSL does not support atomic<f32>, so these are declared as atomic<u32> (raw bits)
        // and emulated via a CAS loop in WGSLCodeGenerator.GenerateCode(GenericAtomic).
        private HashSet<int> _floatAtomicParameters = new HashSet<int>();
        // Subset of _atomicParameters where the atomic has unsigned semantics.
        // WGSL's atomicMin/atomicMax on i32 do signed comparisons, so unsigned
        // reductions need atomic<u32> buffers and u32 values.
        private HashSet<int> _unsignedAtomicParameters = new HashSet<int>();
        // Params (or body-struct view fields) that need spinlock companion buffers for
        // i64/f64 Min/Max/Exchange atomics. These require both halves of the emulated
        // 64-bit value to update atomically, which WGSL can't do without a lock.
        // Key: (ParamIdx, FieldIdx). FieldIdx=-1 for direct view params; FieldIdx>=0
        // for a view field of a body struct parameter at that field index.
        private HashSet<(int ParamIdx, int FieldIdx)> _i64SpinlockParams = new HashSet<(int, int)>();
        // Maps spinlock key -> lock buffer binding name (set during GenerateHeader /
        // pre-populated in the constructor so body generation can resolve the name first).
        private Dictionary<(int ParamIdx, int FieldIdx), string> _lockBufferNames = new Dictionary<(int, int), string>();
        private HashSet<Value> _hoistedPrimitives = new HashSet<Value>();
        // Tracks WGSL variable names that hold pointer aliases (e.g., "v_27_f0" which is 'let v_27_f0 = &param1_f0;').
        // The post-processor checks this to avoid converting 'let v_28 = v_27_f0;' to 'v_28 = v_27_f0;'
        // which would be a type error (can't assign a pointer to a 'var' variable in WGSL).
        private HashSet<string> _viewPointerVarNames = new HashSet<string>();
        private HashSet<int> _emulatedF64Params = new HashSet<int>();
        private HashSet<int> _emulatedI64Params = new HashSet<int>();
        // Tracks synthetic uniformity counter variables already declared in this kernel.
        // Prevents WGSL "redeclaration" errors when multiple loops need the same counter.
        private HashSet<string> _declaredSyntheticCounters = new HashSet<string>();
        private List<DynamicSharedOverrideInfo> _dynamicSharedOverrides = new List<DynamicSharedOverrideInfo>();
        private bool _usesBroadcast = false;
        private string _broadcastType = "i32"; // WGSL type for _broadcast_temp (set by ScanForSubgroupAndBroadcastUsage)
        private bool _usesPredicateBarrier; // _pred_barrier_count / _pred_barrier_result needed (set by ScanForSubgroupAndBroadcastUsage)
        private bool _usesSubgroups = false;
        private bool _usesBarriers = false;
        // Set to true by GenerateGroupAllReduce so the module-scope atomic<i32> workgroup var is emitted.
        // The static handler sets this via the public property to signal the need for _grp_reduce_i32.
        private bool _usesGroupReduce = false;
        /// <summary>Set to true by GenerateGroupAllReduce to request emission of <c>var&lt;workgroup&gt; _grp_reduce_i32: atomic&lt;i32&gt;</c>.</summary>
        public override bool UsesGroupReduce { get => _usesGroupReduce; set => _usesGroupReduce = value; }
        // Tracks view params with sub-word element types (1=byte, 2=short/half).
        // WGSL declares these as array<atomic<u32>> but element access must extract sub-word values.
        private Dictionary<int, int> _subWordParams = new Dictionary<int, int>(); // paramIndex -> elementByteSize
        // Float16 sub-word params need f16-to-f32 conversion instead of sign extension
        private HashSet<int> _subWordFloat16Params = new HashSet<int>();
        // Kernel params (or the buffers behind them, mapped through helper call chains) that
        // are the target of ANY Store / GenericAtomic / AtomicCAS in the kernel or any helper
        // it calls. A sub-word param that is NEVER written needs no atomic RMW for its packed
        // stores (there are none), so its buffer can be declared plain array<u32> and read with
        // a plain indexed load instead of atomicLoad. Populated by ScanForStoredSubWordParams().
        private HashSet<int> _storedSubWordParams = new HashSet<int>();
        // The subset of _storedSubWordParams that is the target of a GenericAtomic / AtomicCAS (kept atomic under
        // [ExclusiveWordWrites]: an atomic operation needs the atomic<u32> binding).
        private HashSet<int> _atomicOpSubWordParams = new HashSet<int>();
        // Kernel params whose BUFFER (not a loaded value) is passed by pointer to a NoInlining
        // helper. Such a buffer's WGSL binding type must match the helper's ptr param type, and
        // the helper generator independently declares sub-word f16 ptr params as atomic<u32>.
        // We therefore never demote a helper-passed f16 param to plain u32 (would mismatch at the
        // call site). Populated by ScanForStoredSubWordParams().
        private HashSet<int> _paramPassedToHelper = new HashSet<int>();
        // READ-ONLY Float16 sub-word params that get their own direct binding and are demoted from
        // array<atomic<u32>> + atomicLoad to array<u32> + plain indexed load. Computed ONCE in
        // GenerateCode (after PreScanEmulatedParameters, before body generation) so both the load
        // sites (body gen) and the binding declaration (GenerateHeader, runs after body) agree.
        // The atomicLoad on a small weight buffer read by tens of millions of threads serializes
        // (~220x slower measured); a plain load of a never-atomically-written buffer is value-identical.
        private HashSet<int> _plainSubWordParams = new HashSet<int>();
        private HashSet<int> _subWordBFloat16Params = new HashSet<int>();
        // FP8 sub-word params (1-byte storage, 4 per atomic<u32>): paramIdx -> isE4M3
        // (true = Float8E4M3, false = Float8E5M2). Load/store apply _e4m3/_e5m2 conversion.
        private Dictionary<int, bool> _subWordFloat8Params = new Dictionary<int, bool>();
        // FP4 sub-word params (1-byte storage, 4-bit value in the LOW NIBBLE, 4 per atomic<u32>):
        // single type (Float4E2M1, no Inf/NaN). Load/store apply _e2m1 conversion.
        private HashSet<int> _subWordFloat4Params = new HashSet<int>();
        // Packed 4-bit int params (QInt4/QUInt4): TRUE 4-bit packing - 2 nibbles per byte, 8 per
        // atomic<u32> word (NOT 4 like FP4's 1-byte storage). Load extracts the (idx&7) nibble of
        // word (idx>>3) and sign-extends (signed QInt4); store is an atomic nibble RMW. Distinct from
        // _subWordFloat4Params/_subWordParams which assume >=1 whole byte per element.
        private HashSet<int> _subWordQInt4Params = new HashSet<int>();
        // _kernelReferencesFP8Helpers / _kernelReferencesFP4Helpers are declared protected on the
        // base WGSLCodeGenerator (next to the bf16/f16 twins) so the base FloatAsIntCast/
        // IntAsFloatCast lowering can set them for FP8/FP4 radix-key extraction; the header
        // emission below reads them.
        // Unsigned sub-word params need zero-extension instead of sign extension
        private HashSet<int> _subWordUnsignedParams = new HashSet<int>();
        // Maps LEA variable names to their sub-word param index (for Load/Store extraction)
        private Dictionary<string, int> _subWordLEAVars = new Dictionary<string, int>();
        // For body-struct view-field LEAs, the WGSL binding name is `param{outerN}_f{fieldIdx}`,
        // not `param{N}`. The sub-word Load/Store codegen (which assumes `param{idx}`) needs the
        // explicit binding name. Populated alongside _subWordLEAVars when we hit a body-struct
        // sub-word view field LEA; the Load/Store paths look up this map and use the value as
        // the binding identifier.
        private Dictionary<int, string> _subWordBodyStructBindingNames = new Dictionary<int, string>();
        // Maps variable names to their emulation info (param index, body-struct field index, is emu_f64).
        // FieldIdx=-1 for direct view-param access; FieldIdx>=0 for body-struct view-field access.
        // The spinlock lookup uses (ParamIndex, FieldIdx) as the key so body-struct view fields
        // get their own lock buffer separate from direct-param locks.
        private Dictionary<string, (int ParamIndex, int FieldIdx, bool IsF64)> _emulatedVarMappings = new Dictionary<string, (int, int, bool)>();
        // Maps cross-block pointer variable names to inline expressions (e.g. "param1[v_3_idx]")
        // This fixes WGSL scoping: pointers declared in one switch case are not visible in another.
        private Dictionary<string, string> _crossBlockPointerExprs = new Dictionary<string, string>();
        // The _crossBlockPointerExprs entries that are an array ELEMENT (`binding[offset]`, an lvalue) rather than an
        // already-loaded value (the sub-word / FP8 / FP4 extract expressions). Load and Store must go through
        // atomicLoad / atomicStore when that element's buffer is array<atomic<T>> (a view used by an Atomic.* op AND
        // read or written plainly): substituting the bare element gave "cannot assign 'atomic<i32>' to 'i32'"
        // (SpawnDev.Codecs ExactPaletteBuilder.InsertKernel, VP8/VP9/AV1 encoders, 2026-10-23).
        private HashSet<string> _crossBlockElementPointers = new HashSet<string>();
        // Set of LoadElementAddress Values that cross block boundaries
        private HashSet<Value> _crossBlockPointers = new HashSet<Value>();
        // Tracks `let` bindings already emitted (e.g. shared memory pointers from NewView).
        // SEPARATE from declaredVariables to avoid poisoning Declare() — see NV1080 audit.
        private readonly HashSet<string> _emittedLetBindings = new HashSet<string>();
        // Counter for unique inlining namespaces — each inlining gets a unique offset
        // to avoid variable name collisions with kernel-scope declarations.
        private int _inlineCounter = 0;
        // Scalar packing manifest — populated during GenerateHeader(), used by SetupParameterBindings()
        private List<ScalarPackingEntry> _scalarManifest = new List<ScalarPackingEntry>();
        // View offset scalar slots — maps param.Index → slot index in _scalar_params
        // where the element offset for that buffer binding is stored.
        // Used by GetField to read ArrayView Field 1 (Index) from _scalar_params instead of hardcoding 0.
        private Dictionary<int, int> _viewOffsetScalarSlots = new Dictionary<int, int>();
        // Parallel to _viewOffsetScalarSlots, but for the TRUE element count of a packed-4-bit DIRECT
        // view param. GetViewLength on a packed-4-bit buffer cannot use arrayLength()*8 (it rounds UP to
        // the 32-bit-word boundary - wrong for N not a multiple of 8), so the host sends the exact count
        // here (filled from viewElementCounts, like the body-struct ViewCountSlot). Reserved + the manifest
        // entry created in lockstep with the offset slot (passes at ~930 and ~2284); read in GetViewLength.
        private Dictionary<int, int> _viewCountScalarSlots = new Dictionary<int, int>();
        // Tracked during body generation: set true when any _scalar_params[ reference is emitted.
        // Avoids expensive Builder.ToString().Contains() call in GenerateHeader().
        private bool _bodyReferencesScalarParams = false;
        private CFG<ReversePostOrder, Forwards> _cfg;
        private Dominators<Backwards> _postDominators;
        private Loops<ReversePostOrder, Forwards> _loops;
        private GeneratorArgs _generatorArgs;

        // --- Body Struct Decomposition ---
        // A "body struct" is a struct parameter (e.g. IGridStrideKernelBody implementations like
        // ReductionImplementation) that contains ArrayView fields mixed with scalar fields.
        // WGSL cannot represent such a struct as a single buffer binding, so we decompose it:
        // - Each view field gets its own storage buffer binding: param{N}_f{fieldIdx}
        // - Scalar fields are packed into _scalar_params
        //
        // _bodyStructParams: paramIndex → list of field info
        // _bodyStructAtomicFields: (paramIndex, fieldIndex) → true if this view field is atomic
        // _bodyStructAtomicFloatFields: (paramIndex, fieldIndex) → true if float atomic
        private Dictionary<int, List<BodyStructFieldInfo>> _bodyStructParams = new Dictionary<int, List<BodyStructFieldInfo>>();
        // _bodyStructOutputFields: (paramIndex, fieldIndex) → true if this view field
        // is the target of any Store / GenericAtomic in the kernel or any helper it
        // calls. Output fields must be excluded from coalesce because the host doesn't
        // copy back from the coalesced buffer to the original output ArrayView's GPU
        // storage.
        private HashSet<(int paramIdx, int fieldIdx)> _bodyStructOutputFields = new HashSet<(int, int)>();
        private HashSet<(int paramIdx, int fieldIdx)> _bodyStructAtomicFields = new HashSet<(int, int)>();
        private HashSet<(int paramIdx, int fieldIdx)> _bodyStructAtomicFloatFields = new HashSet<(int, int)>();
        private HashSet<(int paramIdx, int fieldIdx)> _bodyStructUnsignedAtomicFields = new HashSet<(int, int)>();
        // Subset of _bodyStructAtomicFields where the element type is emulated 64-bit (emu_i64, emu_u64, emu_f64).
        // WGSL doesn't support atomic on vec2<u32>, so these buffers use plain storage and
        // the reduction's final write uses a plain store instead of an atomic operation.
        private HashSet<(int paramIdx, int fieldIdx)> _bodyStructEmulated64AtomicFields = new HashSet<(int, int)>();

        // Deferred var declarations for structured multi-block code gen.
        // In WGSL, 'var' inside if/else/loop is block-scoped, so declaring inside
        // one branch makes the variable invisible to sibling branches. We collect
        // declarations here and insert them at function scope after code gen.
        private readonly List<string> _deferredVarDeclarations = new List<string>();
        private bool _useDeferredDeclarations = false;
        // Set to true during GenerateCode() for scan/sort kernels to enable
        // block-level WGSL comments and structured code gen tracing.
        private bool _isScanKernel = false;
        // Unique-per-loop sentinel id for the two-pass uniform-break resolution (GenerateLoopConstruct).
        private int _ufBreakSentinelCounter = 0;

        /// <summary>
        /// Describes one field of a decomposed body struct parameter.
        /// </summary>
        private sealed class BodyStructFieldInfo
        {
            public int FieldIndex { get; init; }
            public TypeNode FieldType { get; init; } = null!;
            public bool IsView { get; init; }   // true → gets its own buffer binding
            public bool IsScalar { get; init; } // true → packed into _scalar_params OR is view metadata
            // For view fields: the WGSL binding name (e.g. "param1_f0")
            public string BindingName { get; set; } = "";
            // For scalar fields: the slot index in _scalar_params (-1 if view metadata)
            public int ScalarSlot { get; set; } = -1;
            // True if this scalar field is metadata of a preceding view field (e.g. ArrayView1D.Length)
            // These fields use arrayLength(&bindingName) instead of _scalar_params
            public bool IsViewMetadata { get; set; } = false;
            // For IsViewMetadata fields: the binding name of the associated view field
            public string AssociatedViewBindingName { get; set; } = "";
            // True if this is a length field (Int64 following a view), false if flag (Int8 following a view)
            public bool IsLengthField { get; set; } = false;
            // For view fields: the scalar slot index for the view offset (-1 if none)
            // Populated during GenerateHeader so LoadElementAddress can inject _scalar_params[slot]
            public int ViewOffsetSlot { get; set; } = -1;
            // For packed-struct view fields: the scalar slot index for the element count (-1 if none)
            // Used by the length field generator to read the true element count from the CPU.
            public int ViewCountSlot { get; set; } = -1;
        }
        // Coalesce-group manifest: one entry per group of view fields that share a
        // storage-buffer binding. Exported to the runtime via WebGPUCompiledKernel.
        // The data type is the PUBLIC CoalesceGroupEntry on SpawnDev.ILGPU.WebGPU.Backend so
        // it can flow through CompiledKernel to the runtime accelerator. Each entry is either
        // a body-struct group (IsDirectParam=false; MemberFieldIndices used) or a direct-param
        // group (IsDirectParam=true; MemberDirectParamIndices used). Same dispatch path
        // concatenates members and binds once.
        // Maintained as a side-car (not on BodyStructFieldInfo) because GenerateHeader rebuilds
        // _bodyStructParams; side-car data survives that rebuild.
        private List<CoalesceGroupEntry> _coalesceGroups = new();
        // Lookup: (paramIdx, fieldIdx) → which group this body-struct field belongs to.
        private Dictionary<(int paramIdx, int fieldIdx), CoalesceGroupEntry> _coalesceMembership = new();
        // Subset: (paramIdx, fieldIdx) keys that are body-struct LEADERS — only leaders emit a @binding declaration.
        private HashSet<(int paramIdx, int fieldIdx)> _coalesceLeaders = new();

        // Direct-param coalesce — same pattern keyed by IR parameter index instead of (paramIdx, fieldIdx).
        // (rc.16 direct-param coalesce, 2026-05-05.)
        private Dictionary<int, CoalesceGroupEntry> _directParamCoalesceMembership = new();
        private HashSet<int> _directParamCoalesceLeaders = new();
        // Direct-param outputs (kernel writes to them); excluded from coalesce.
        // Populated by ScanForBodyStructOutputs alongside _bodyStructOutputFields.
        private HashSet<int> _directParamOutputs = new HashSet<int>();
        // Per-direct-param scalar slot holding the u32-slot offset within the coalesced buffer.
        // Set during DecideCoalesceGroups → consumed by GenerateHeader (allocates the scalar slot)
        // and LoadElementAddress emit (which references _scalar_params[slot] in the address expression).
        private Dictionary<int, int> _directParamCoalesceViewOffsetSlots = new();
        // _bodyStructFieldVars: (paramIndex, fieldIndex) → WGSL variable name
        // Used by GetField code generation to redirect field accesses to the appropriate binding.
        private Dictionary<(int, int), string> _bodyStructFieldVars = new Dictionary<(int, int), string>();

        // --- Packed Struct Support ---
        // When a view's element type is a struct containing emulated 64-bit fields (emu_f64, emu_i64, emu_u64),
        // the WGSL struct's std430 alignment may differ from the CPU struct's layout. For example:
        //   RadixSortPair<double, int> on CPU: double @0, int @8, 16 bytes (4 of trailing padding)
        //   In WGSL with Ozaki emu_f64=vec4<f32>: stride = roundup(16, 16+4) = 32 bytes  ← mismatch!
        // Fix: bind such struct arrays as array<u32> addressed with the CPU layout - ILGPU's field
        // offsets and element size, padding included - so the shader uses the same byte offsets as
        // the host allocator.
        private struct PackedStructFieldInfo
        {
            public string WgslType;      // e.g. "emu_f64", "emu_i64", "i32", "f32", etc.
            public int U32Offset;        // offset in u32 units from element start
            public int U32Count;         // number of u32s this field occupies
            public int StrideU32s;       // u32s per ELEMENT (the struct's size / 4, trailing padding included)
            public int BitShift;         // sub-word field (byte/short): bit position inside its u32 word
            public int BitWidth;         // 32 for a whole-word field, 64 for an emulated one, 8/16 for a sub-word one
            public int ByteOffset;       // byte offset from element start (the layout's source of truth)
            public int ElemBytes;        // the struct's size in bytes
            public bool ByteAddressed;   // size not a multiple of 4: elements share u32 words, so the binding is
                                         // atomic<u32>, _base_idx is a BYTE index and stores are atomic RMW
            public bool IsEmuF64;        // field maps to emu_f64 (f64_to/from_ieee754_bits needed)
            public bool IsEmuI64OrU64;   // field maps to emu_i64 or emu_u64
        }
        // Maps param index → packed field layout (for regular view params with struct+emu element type)
        private Dictionary<int, List<PackedStructFieldInfo>> _packedStructLayouts = new();
        // Maps (bsParamIdx, fieldIdx) → packed field layout (for body-struct view fields with struct+emu element type)
        private Dictionary<(int, int), List<PackedStructFieldInfo>> _packedStructBSFieldLayouts = new();
        // Maps LEA result variable name → (bufferBindingName, fieldLayout)
        // Populated during LoadElementAddress, consumed by Load and Store.
        private Dictionary<string, (string BindingName, List<PackedStructFieldInfo> Layout)> _packedStructLEAVars = new();

        /// <summary>
        /// Names of LoadElementAddress result pointers that index a bool-remapped shared
        /// (workgroup) array — i.e. <c>&amp;shared_N[i]</c> where shared_N is declared
        /// <c>array&lt;i32, N&gt;</c> in place of the illegal <c>array&lt;bool, N&gt;</c>
        /// (see SharedMemoryResolver.BoolRemappedVars). Load/Store of these pointers convert
        /// between WGSL <c>bool</c> and the stored <c>i32</c> 0/1 representation.
        /// </summary>
        private readonly HashSet<string> _boolSharedPtrs = new();

        /// <summary>
        /// True when <paramref name="ptr"/> is an IR pointer into shared (workgroup) memory
        /// whose element type is <c>bool</c>. Such arrays are declared <c>array&lt;i32,N&gt;</c>
        /// (WGSL forbids workgroup bool), so Load/Store must convert i32 0/1 ↔ WGSL bool. This
        /// is the IR-type-based detection that survives pointer casts (PointerCast/AddressSpaceCast),
        /// which the name-based <see cref="_boolSharedPtrs"/> set does not always track.
        /// </summary>
        private bool IsBoolSharedPointer(Value ptr)
        {
            return ptr.Type is global::ILGPU.IR.Types.PointerType pt
                && pt.AddressSpace == MemoryAddressSpace.Shared
                && TypeGenerator[pt.ElementType] == "bool";
        }
        // Maps LoadFieldAddress result var name → (bindingName, field info) for NON-emulated scalar fields
        // (emu_f64/emu_i64 fields from LoadFieldAddress are registered in _emulatedVarMappings instead)
        private Dictionary<string, (string BindingName, PackedStructFieldInfo FieldInfo)> _packedScalarFieldPtrs = new();

        public WGSLKernelFunctionGenerator(
            in GeneratorArgs args,
            Method method,
            Allocas allocas)
            : base(args, method, allocas)
        {
            _generatorArgs = args;
            EntryPoint = args.EntryPoint;
            DynamicSharedAllocations = args.DynamicSharedAllocations;
            _cfg = method.Blocks.CreateCFG();
            _postDominators = _cfg.Blocks.CreatePostDominators();
            _loops = _cfg.CreateLoops();

            ScanForAtomicUsage();
            // Pre-populate lock buffer names immediately after scan, BEFORE body generation.
            // GenerateHeader creates these names too (for WGSL emission), but body generation
            // runs first and needs the names to exist when it encounters GenericAtomic nodes.
            foreach (var key in _i64SpinlockParams)
            {
                _lockBufferNames[key] = key.FieldIdx >= 0
                    ? $"_lock_bs{key.ParamIdx}_f{key.FieldIdx}"
                    : $"_lock_param{key.ParamIdx}";
            }
            // CRITICAL: ScanBodyStructParams must run before body generation
            // because SetupParameterBindings (called during body generation) needs _bodyStructParams.
            // GenerateHeader runs AFTER body generation, so we cannot rely on GenerateHeader
            // to populate _bodyStructParams.
            ScanBodyStructParams();
            // Identify body-struct view fields that are kernel OUTPUTS (target of any
            // Store / GenericAtomic in the kernel or any helper it calls). Output
            // fields must NOT be coalesced — coalesce concatenates input data into a
            // shared buffer and binds once; output writes within the kernel land in
            // that shared buffer, NOT in the original output ArrayView's GPU storage.
            // Without this exclusion, Tests23_RegisterHeavyBody_UnitExtent_NoLaunchFailure
            // returns 0 instead of 5194 — kernel writes Out[0]=sum into the coalesced
            // input buffer instead of into bOut's actual storage.
            ScanForBodyStructOutputs();
            // After scan, decide whether this kernel exceeds the device's binding limit and
            // needs coalescing. Mutates BodyStructFieldInfo.BindingName + IsCoalesceMember/Leader
            // so the rest of the codegen path emits one binding per group instead of one per field.
            DecideCoalesceGroups();
            ReserveCoalesceMemberCountSlots();

            // Bug D phase 7 (2026-05-05): scan kernel IR for MethodCall nodes and record
            // observed address spaces for each ViewType arg passed to a NoInlining helper.
            // Helpers are emitted in PARALLEL with the kernel via WGSLFunctionGenerator;
            // ILGPU IR doesn't propagate `AddressSpace.Shared` into helper parameter types
            // at our optimization level, so the helper's signature defaults to
            // `ptr<storage, ...>` even when the kernel passes a workgroup pointer
            // (Tint rejects the type mismatch at the call site). This scan runs in the
            // kernel constructor (sequential, before parallel GenerateCode) and writes
            // into the shared `_args.HelperParamAddressSpaces` dict — the helper's
            // GenerateHeaderStub reads from it to override the WGSL ptr type.
            ScanCallSiteAddressSpaces();

            if (!EntryPoint.IsExplicitlyGrouped && method.Parameters.Count > 0)
            {
                var indexParam = method.Parameters[0];
                foreach (var block in method.Blocks)
                {
                    foreach (var entry in block)
                    {
                        if (entry.Value is Store store && store.Value == indexParam)
                        {
                            _indexParameterAddress = store.Target;
                            goto FoundIndexParam;
                        }
                    }
                }
            FoundIndexParam:;
            }
        }

        private void ScanForAtomicUsage()
        {
            // Scan the kernel's own blocks for atomic operations
            ScanBlocksForAtomics(Method.Blocks, paramIndex => paramIndex);

            // Also scan called helper functions recursively
            var visited = new HashSet<global::ILGPU.IR.Method>();
            ScanMethodCallsRecursive(Method, paramIndex => paramIndex, visited);
        }

        // Walk all Store / GenericAtomic ops in the kernel (and all helper methods it
        // calls) and identify body-struct view fields that are the WRITE TARGET. These
        // fields cannot participate in coalesce — the coalesce path concatenates input
        // data into a shared buffer at host-time and binds it once; output writes
        // within the kernel land in that shared buffer rather than in the original
        // output ArrayView's GPU storage. The host doesn't copy back, so the output
        // buffer stays at zero. Surfaced 2026-05-05 by Tests23_RegisterHeavyBody —
        // 12 ArrayView<int> fields plus an Out field, all coalesced together, kernel
        // writes Out[0]=sum into the shared buffer instead of bOut.
        /// <summary>
        /// Scans the kernel IR (and recursively any reachable NoInlining helpers) for
        /// `MethodCall` nodes and records the observed `MemoryAddressSpace` for each
        /// `ViewType` argument passed to non-inlined helpers. Populates
        /// <c>_args.HelperParamAddressSpaces[(callee, paramIdx)]</c> when the arg's
        /// IR Type is `AddressSpaceType.Shared` / `Local` (i.e. workgroup or function
        /// memory). The helper's `GenerateHeaderStub` reads this dict to override the
        /// WGSL ptr storage class — without it, ILGPU's IR doesn't propagate
        /// `Shared` into the helper's parameter type and the signature defaults to
        /// `ptr&lt;storage, ...&gt;` which Tint rejects when the caller passes
        /// `ptr&lt;workgroup, ...&gt;`. (Bug D phase 7, 2026-05-05.)
        /// </summary>
        private void ScanCallSiteAddressSpaces()
        {
            var visited = new HashSet<global::ILGPU.IR.Method>();
            ScanCallSiteAddressSpacesInternal(Method, visited);
        }

        private void ScanCallSiteAddressSpacesInternal(
            global::ILGPU.IR.Method m,
            HashSet<global::ILGPU.IR.Method> visited)
        {
            if (!visited.Add(m)) return;
            foreach (var block in m.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is not MethodCall call) continue;
                    var callee = call.Target;
                    // Inline helpers don't get a fn-def signature — only NoInline
                    // helpers need the address space override.
                    if (_generatorArgs.HelperMethods.ContainsKey(callee)) continue;
                    if (callee.HasFlags(global::ILGPU.IR.MethodFlags.External)
                        || callee.HasFlags(global::ILGPU.IR.MethodFlags.Intrinsic))
                        continue;

                    // Coalesce-aware helper sig (local.15+): track which arg positions
                    // share a coalesced leader binding so the helper can collapse same-group
                    // ptr args into 1 leader + N offset args. Builds a per-call group map
                    // first, then promotes each (callee, argIdx) entry into the shared dict.
                    var perCallGroups = new Dictionary<string, List<int>>(); // groupKey -> [argIdx1, argIdx2, ...]
                    var perCallEntryStaging = new Dictionary<int, HelperParamCoalesceEntry>();

                    for (int argIdx = 0; argIdx < call.Count; argIdx++)
                    {
                        var arg = call.Nodes[argIdx].Resolve();
                        if (arg.Type is global::ILGPU.IR.Types.AddressSpaceType ast)
                        {
                            var argAddrSpace = ast.AddressSpace;
                            // Only record non-Generic / non-Global — those are the
                            // cases where the helper signature default ("storage")
                            // would mismatch the caller's actual ptr type. Generic
                            // and Global both map to "storage" in WGSL so the default
                            // is correct.
                            if (argAddrSpace == global::ILGPU.IR.MemoryAddressSpace.Shared
                                || argAddrSpace == global::ILGPU.IR.MemoryAddressSpace.Local)
                            {
                                var key = (callee, argIdx);
                                // First-write-wins; if multiple call sites pass different
                                // address spaces for the same param, the first observed
                                // wins (subsequent calls with mismatched address space
                                // would need helper monomorphization, deferred to v8).
                                if (!_generatorArgs.HelperParamAddressSpaces.ContainsKey(key))
                                    _generatorArgs.HelperParamAddressSpaces[key] = argAddrSpace;
                            }
                        }

                        // Coalesce-aware sig scan. Resolve the arg to a kernel Parameter (if any).
                        // If the parameter is a member of a direct-param coalesce group, stage
                        // a HelperParamCoalesceEntry. After the loop, designate the FIRST member
                        // per group as the leader (gets the leader ptr arg) and copy all entries
                        // into _generatorArgs.HelperParamCoalesceInfo.
                        var argParam = ResolveToParameter(arg);
                        if (argParam != null
                            && _directParamCoalesceMembership.TryGetValue(argParam.Index, out var dpGroup))
                        {
                            int voSlot = _viewOffsetScalarSlots.TryGetValue(argParam.Index, out var slot) ? slot : -1;
                            // Element WGSL type for the leader binding (e.g. "atomic<u32>" for sub-word,
                            // "i32"/"u32"/"f32" for v1).
                            string leaderElemWgslType = dpGroup.BindingWgslType;
                            perCallEntryStaging[argIdx] = new HelperParamCoalesceEntry
                            {
                                GroupKey = dpGroup.BindingName,
                                LeaderBindingName = dpGroup.BindingName,
                                LeaderBindingWgslElementType = leaderElemWgslType,
                                IsLeader = false, // promoted below
                                OffsetScalarSlot = voSlot,
                                IsSubWord = dpGroup.IsSubWord,
                                SubWordElementByteSize = dpGroup.SubWordElementByteSize,
                            };
                            if (!perCallGroups.TryGetValue(dpGroup.BindingName, out var groupList))
                            {
                                groupList = new List<int>();
                                perCallGroups[dpGroup.BindingName] = groupList;
                            }
                            groupList.Add(argIdx);
                        }
                    }

                    // Designate the first arg in each group as the leader and promote all
                    // staged entries into the shared HelperParamCoalesceInfo dict.
                    foreach (var kvp in perCallGroups)
                    {
                        if (kvp.Value.Count == 0) continue;
                        int leaderArgIdx = kvp.Value[0];
                        perCallEntryStaging[leaderArgIdx].IsLeader = true;
                    }
                    foreach (var coalEntry in perCallEntryStaging)
                    {
                        var coalKey = (callee, coalEntry.Key);
                        if (!_generatorArgs.HelperParamCoalesceInfo.ContainsKey(coalKey))
                            _generatorArgs.HelperParamCoalesceInfo[coalKey] = coalEntry.Value;
                    }
                    // Recurse into the callee's body so transitive calls are also
                    // scanned (a kernel-side helper passing the workgroup view to
                    // another helper still needs the second-level signature override).
                    ScanCallSiteAddressSpacesInternal(callee, visited);
                }
            }
        }

        private void ScanForBodyStructOutputs()
        {
            static (int Param, int Field) identity(int param, int field) => (param, field);
            ScanBlocksForBodyStructOutputs(Method.Blocks, identity);

            var visited = new HashSet<global::ILGPU.IR.Method>();
            ScanMethodCallsForBodyStructOutputs(Method, identity, visited);
        }

        /// <param name="blocks">The blocks to scan.</param>
        /// <param name="paramMapper">Maps (parameter index, body-struct field) of the scanned method to the KERNEL's
        /// (parameter index, field); a parameter index of -1 = not a kernel buffer. A helper's own parameter index means
        /// nothing in the kernel: before this mapper, a store through a NoInlining helper's parameter 1 credited KERNEL
        /// parameter 1.</param>
        private void ScanBlocksForBodyStructOutputs(
            IEnumerable<global::ILGPU.IR.BasicBlock> blocks,
            Func<int, int, (int Param, int Field)> paramMapper)
        {
            foreach (var block in blocks)
            {
                foreach (var entry in block)
                {
                    Value? target = null;
                    if (entry.Value is global::ILGPU.IR.Values.Store store)
                        target = store.Target;
                    else if (entry.Value is global::ILGPU.IR.Values.GenericAtomic atomic)
                        target = atomic.Target;
                    else if (entry.Value is global::ILGPU.IR.Values.AtomicCAS cas)
                        target = cas.Target;
                    if (target == null) continue;

                    foreach (var (rawParam, rawFieldIdx) in ResolveWrittenParameters(target))
                    {
                        var (paramIndex, fieldIdx) = paramMapper(rawParam.Index, rawFieldIdx);
                        if (paramIndex < 0) continue;
                        if (fieldIdx >= 0
                            && _bodyStructParams.TryGetValue(paramIndex, out var bsFields)
                            && fieldIdx < bsFields.Count
                            && bsFields[fieldIdx].IsView)
                        {
                            _bodyStructOutputFields.Add((paramIndex, fieldIdx));
                        }
                        else if (fieldIdx < 0)
                        {
                            // Direct ArrayView parameter that is the target of a write.
                            // Excluded from direct-param coalesce by DecideCoalesceGroups
                            // because the runtime concatenation path doesn't write back to
                            // each member's individual GPU buffer (mirrors body-struct
                            // output exclusion, rc.27). (rc.16 direct-param coalesce,
                            // 2026-05-05.)
                            _directParamOutputs.Add(paramIndex);
                        }
                    }
                }
            }
        }

        private void ScanMethodCallsForBodyStructOutputs(
            global::ILGPU.IR.Method method,
            Func<int, int, (int Param, int Field)> paramMapper,
            HashSet<global::ILGPU.IR.Method> visited)
        {
            if (!visited.Add(method)) return;

            foreach (var block in method.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is not global::ILGPU.IR.Values.MethodCall methodCall) continue;
                    var targetMethod = methodCall.Target;
                    var targetParams = targetMethod.Parameters.ToArray();
                    // target parameter index -> the kernel (parameter, field) its argument points into
                    var paramMap = new Dictionary<int, (int Param, int Field)>();
                    for (int argIdx = 0; argIdx < methodCall.Count && argIdx < targetParams.Length; argIdx++)
                        foreach (var (parentParam, parentField) in ResolveWrittenParameters(methodCall[argIdx]))
                        {
                            var mapped = paramMapper(parentParam.Index, parentField);
                            if (mapped.Param >= 0)
                                paramMap[targetParams[argIdx].Index] = mapped;
                        }
                    if (paramMap.Count == 0) continue;
                    (int Param, int Field) childMapper(int param, int field) =>
                        paramMap.TryGetValue(param, out var k) ? (k.Param, k.Field >= 0 ? k.Field : field) : (-1, -1);
                    // per call site (each passes its own buffers); the recursion guard is per caller
                    ScanBlocksForBodyStructOutputs(targetMethod.Blocks, childMapper);
                    ScanMethodCallsForBodyStructOutputs(targetMethod, childMapper, visited);
                }
            }
        }

        /// <summary>
        /// Whole-module scan that records, for each kernel parameter: (a) whether it is ever the
        /// target of a Store / GenericAtomic / AtomicCAS (in the kernel OR any helper it calls,
        /// mapped back to the kernel param through the call chain) — <see cref="_storedSubWordParams"/>;
        /// and (b) whether its buffer is passed by pointer to a helper — <see cref="_paramPassedToHelper"/>.
        /// A sub-word Float16 param that is NEVER written and NEVER passed to a helper can have its
        /// atomic RMW machinery elided (plain array&lt;u32&gt; binding + plain indexed load). Mirrors the
        /// helper-param→kernel-param mapping used by <see cref="ScanForAtomicUsage"/> so a write hidden
        /// inside a NoInlining helper is correctly attributed to the kernel param that backs it.
        /// Conservative: any store that cannot be resolved to a param is simply not credited (it can
        /// only fail to demote something, never wrongly demote a written buffer).
        /// </summary>
        private void ScanForStoredSubWordParams()
        {
            ScanBlocksForStoredParams(Method.Blocks, paramIndex => paramIndex);
            var visited = new HashSet<global::ILGPU.IR.Method>();
            ScanMethodCallsForStoredParams(Method, paramIndex => paramIndex, visited);
        }

        private void ScanBlocksForStoredParams(
            IEnumerable<global::ILGPU.IR.BasicBlock> blocks,
            Func<int, int> paramMapper)
        {
            foreach (var block in blocks)
            {
                foreach (var entry in block)
                {
                    Value? target = null;
                    bool isAtomicOp = false;
                    if (entry.Value is global::ILGPU.IR.Values.Store store)
                        target = store.Target;
                    else if (entry.Value is global::ILGPU.IR.Values.GenericAtomic atomic)
                        { target = atomic.Target; isAtomicOp = true; }
                    else if (entry.Value is global::ILGPU.IR.Values.AtomicCAS cas)
                        { target = cas.Target; isAtomicOp = true; }
                    if (target == null) continue;

                    foreach (var (param, _) in ResolveWrittenParameters(target))
                    {
                        int kernelParamIdx = paramMapper(param.Index);
                        if (kernelParamIdx >= 0)
                        {
                            _storedSubWordParams.Add(kernelParamIdx);
                            // an atomic operation needs the atomic<u32> binding: [ExclusiveWordWrites] cannot demote it
                            if (isAtomicOp) _atomicOpSubWordParams.Add(kernelParamIdx);
                        }
                    }
                }
            }
        }

        private void ScanMethodCallsForStoredParams(
            global::ILGPU.IR.Method method,
            Func<int, int> parentParamMapper,
            HashSet<global::ILGPU.IR.Method> visited)
        {
            if (!visited.Add(method)) return;

            foreach (var block in method.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is not global::ILGPU.IR.Values.MethodCall methodCall) continue;

                    var targetMethod = methodCall.Target;
                    var paramMap = new Dictionary<int, int>();
                    var targetParams = targetMethod.Parameters.ToArray();
                    // A view-taking helper with a body is emitted by THIS generator (once per binding tuple, or inlined at
                    // emission when it allocates shared memory), addressing the kernel's own binding through the same load /
                    // store sites: its accesses follow the binding's declared type, so passing a view to it does not pin the
                    // binding to atomic<u32>. Only another call can hand the buffer to a separately generated function whose
                    // pointer parameter type would have to match. (Geordi, Codecs WebP: Intra4Preds, emitted as a view helper,
                    // kept [ExclusiveWordWrites] work scratch atomic in 3 of 7 stages.)
                    bool sameGeneratorHelper = targetMethod.HasImplementation && WGSLFunctionGenerator.IsMonomorphizedViewHelper(targetMethod);

                    for (int argIdx = 0; argIdx < methodCall.Count && argIdx < targetParams.Length; argIdx++)
                    {
                        var arg = methodCall[argIdx];
                        // Only a BUFFER passed by pointer resolves to a param here; a loaded scalar
                        // value (e.g. weight[i] fed to a conversion) does not, so it is not flagged.
                        foreach (var (parentParam, _) in ResolveWrittenParameters(arg))
                        {
                            int kernelIdx = parentParamMapper(parentParam.Index);
                            if (kernelIdx >= 0)
                            {
                                if (!sameGeneratorHelper) _paramPassedToHelper.Add(kernelIdx);
                                paramMap[targetParams[argIdx].Index] = kernelIdx;
                            }
                        }
                    }

                    if (paramMap.Count > 0)
                    {
                        Func<int, int> childMapper = helperParamIdx =>
                            paramMap.TryGetValue(helperParamIdx, out var k) ? k : -1;
                        ScanBlocksForStoredParams(targetMethod.Blocks, childMapper);
                        ScanMethodCallsForStoredParams(targetMethod, childMapper, visited);
                    }
                }
            }
        }

        /// <summary>
        /// True if the given sub-word Float16 param was demoted to a plain (non-atomic) array&lt;u32&gt;
        /// binding + plain indexed load. Both the load-site codegen and the binding declaration key
        /// off this single set so they always agree on the element type.
        /// </summary>
        private bool IsPlainSubWord(int paramIdx) => _plainSubWordParams.Contains(paramIdx);

        /// <summary>
        /// The u32 word <paramref name="wordIdx"/> of a sub-word view's packed binding: a plain indexed load when the view
        /// was demoted to a plain array&lt;u32&gt; (<see cref="IsPlainSubWord"/>), else <c>atomicLoad</c>. EVERY sub-word load
        /// site goes through here, so a demoted binding can never meet an atomicLoad (a WGSL type error) or the reverse.
        /// </summary>
        private string SubWordWordLoad(int paramIdx, string binding, string wordIdx) =>
            IsPlainSubWord(paramIdx) ? $"{binding}[{wordIdx}]" : $"atomicLoad(&{binding}[{wordIdx}])";

        /// <summary>
        /// Stores <paramref name="bits"/> (masked by <paramref name="mask"/>) at <paramref name="shift"/> in the u32 word
        /// <paramref name="wordIdx"/> of a sub-word view: a plain load / mask / store when the view is plain
        /// (<see cref="IsPlainSubWord"/>: never written, or written under <see cref="ExclusiveWordWritesAttribute"/>), else the
        /// atomic <see cref="WGSLCodeGenerator.SubWordAtomicStore"/>.
        /// </summary>
        private string SubWordStore(int paramIdx, string binding, string wordIdx, string mask, string shift, string bits) =>
            IsPlainSubWord(paramIdx)
                ? $"{{ let _swp = &{binding}[{wordIdx}]; let _sws = {shift}; let _swb = ({bits}) & {mask}u; " +
                  $"*_swp = (*_swp & ~({mask}u << _sws)) | (_swb << _sws); }}"
                : SubWordAtomicStore($"&{binding}[{wordIdx}]", mask, shift, bits);

        /// <summary>True when the kernel method's parameter behind IR parameter <paramref name="paramIdx"/> carries
        /// <see cref="ExclusiveWordWritesAttribute"/> (IR parameter N is C# parameter N of a static kernel, N - 1 of an
        /// instance one; the type is checked to be a view so a shifted index can never pick up another parameter's attribute).</summary>
        private bool HasExclusiveWordWrites(int paramIdx)
        {
            var method = EntryPoint.MethodInfo;
            if (method == null) return false;
            var ps = method.GetParameters();
            int i = method.IsStatic ? paramIdx : paramIdx - 1;
            if (i < 0 || i >= ps.Length) return false;
            if (!ps[i].ParameterType.Name.Contains("ArrayView", StringComparison.Ordinal)) return false;
            return ps[i].IsDefined(typeof(SpawnDev.ILGPU.ExclusiveWordWritesAttribute), false);
        }

        /// <summary>
        /// Recursively walks MethodCall nodes in a method, scanning each called helper
        /// for atomic operations and mapping helper parameters back to kernel parameters.
        /// Handles multi-level call chains (kernel -> helper -> sub-helper -> atomic).
        /// </summary>
        private void ScanMethodCallsRecursive(
            global::ILGPU.IR.Method method,
            Func<int, int> parentParamMapper,
            HashSet<global::ILGPU.IR.Method> visited)
        {
            if (!visited.Add(method)) return; // avoid cycles

            foreach (var block in method.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is global::ILGPU.IR.Values.MethodCall methodCall)
                    {
                        var targetMethod = methodCall.Target;

                        // Build mapping: target method param index -> kernel param index
                        // MethodCall arguments correspond to the target method's parameters
                        var paramMap = new Dictionary<int, int>();
                        int targetParamOffset = 0;
                        var targetParams = targetMethod.Parameters.ToArray();

                        for (int argIdx = 0; argIdx < methodCall.Count && argIdx < targetParams.Length; argIdx++)
                        {
                            var arg = methodCall[argIdx];
                            int targetParamIdx = targetParams[argIdx].Index;

                            // Try to resolve the argument back to a parameter in the parent method
                            if (ResolveToParameterWithFieldChain(arg, out var parentParam, out _))
                            {
                                // Map through parent's mapper to get kernel param index
                                int kernelIdx = parentParamMapper(parentParam!.Index);
                                if (kernelIdx >= 0)
                                    paramMap[targetParamIdx] = kernelIdx;
                            }
                        }

                        if (paramMap.Count > 0)
                        {
                            Func<int, int> childMapper = helperParamIdx =>
                                paramMap.TryGetValue(helperParamIdx, out var kernelIdx) ? kernelIdx : -1;

                            // Scan this helper's blocks for atomics
                            ScanBlocksForAtomics(targetMethod.Blocks, childMapper);

                            // Recurse into sub-helpers
                            ScanMethodCallsRecursive(targetMethod, childMapper, visited);
                        }
                    }
                }
            }
        }

        /// <summary>
        /// Scans IR blocks for atomic operations and records which parameters need
        /// special handling (float atomics, unsigned atomics, i64/f64 spinlocks).
        /// The paramMapper converts a parameter index from the scanned method's scope
        /// to the kernel's parameter index. For the kernel itself, this is identity.
        /// For helper functions, it maps through the call site arguments.
        /// </summary>
        private void ScanBlocksForAtomics(
            IEnumerable<global::ILGPU.IR.BasicBlock> blocks,
            Func<int, int> paramMapper)
        {
            foreach (var block in blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is global::ILGPU.IR.Values.GenericAtomic atomic)
                    {
                        // Resolve the atomic target to a parameter, tracking GetField chain
                        if (ResolveToParameterWithFieldChain(atomic.Target, out var param, out var fieldIdx))
                        {
                            int kernelParamIdx = paramMapper(param!.Index);
                            if (kernelParamIdx < 0) continue; // couldn't map to kernel param

                            // Emulated 64-bit Min/Max/Exchange atomics need a spinlock companion
                            // buffer regardless of whether the target is a direct param or a
                            // body-struct view field — both end up doing dual-u32 CAS loops.
                            var valType = TypeGenerator[atomic.Value.Type];
                            bool isEmu64 = valType == "emu_i64" || valType == "emu_u64" || valType == "emu_f64";
                            bool needsLock = atomic.Kind == global::ILGPU.IR.Values.AtomicKind.Min
                                || atomic.Kind == global::ILGPU.IR.Values.AtomicKind.Max
                                || atomic.Kind == global::ILGPU.IR.Values.AtomicKind.Exchange
                                || (valType == "emu_f64" && atomic.Kind == global::ILGPU.IR.Values.AtomicKind.Add);

                            if (fieldIdx >= 0)
                            {
                                // Atomic on a field of a body struct - track the specific field
                                _bodyStructAtomicFields.Add((kernelParamIdx, fieldIdx));
                                var elemType = atomic.Value.Type;
                                if (elemType is global::ILGPU.IR.Types.PrimitiveType pt &&
                                    (pt.BasicValueType == global::ILGPU.BasicValueType.Float32 ||
                                     pt.BasicValueType == global::ILGPU.BasicValueType.Float16))
                                    _bodyStructAtomicFloatFields.Add((kernelParamIdx, fieldIdx));
                                if (atomic.IsUnsigned)
                                    _bodyStructUnsignedAtomicFields.Add((kernelParamIdx, fieldIdx));
                                if (isEmu64 && needsLock)
                                    _i64SpinlockParams.Add((kernelParamIdx, fieldIdx));
                            }
                            else
                            {
                                // Atomic directly on a parameter
                                _atomicParameters.Add(kernelParamIdx);
                                var elemType = atomic.Value.Type;
                                if (elemType is global::ILGPU.IR.Types.PrimitiveType pt &&
                                    (pt.BasicValueType == global::ILGPU.BasicValueType.Float32 ||
                                     pt.BasicValueType == global::ILGPU.BasicValueType.Float16))
                                    _floatAtomicParameters.Add(kernelParamIdx);
                                if (atomic.IsUnsigned)
                                    _unsignedAtomicParameters.Add(kernelParamIdx);
                                if (isEmu64 && needsLock)
                                    _i64SpinlockParams.Add((kernelParamIdx, -1));
                            }
                        }
                    }
                    else if (entry.Value is global::ILGPU.IR.Values.AtomicCAS cas)
                    {
                        if (ResolveToParameterWithFieldChain(cas.Target, out var param, out var fieldIdx))
                        {
                            int kernelParamIdx = paramMapper(param!.Index);
                            if (kernelParamIdx < 0) continue;

                            if (fieldIdx >= 0)
                                _bodyStructAtomicFields.Add((kernelParamIdx, fieldIdx));
                            else
                                _atomicParameters.Add(kernelParamIdx);
                        }
                    }
                }
            }
        }

        /// <summary>
        /// Pre-populates _bodyStructParams by classifying struct parameters as body structs.
        /// MUST be called from the constructor, before body generation and SetupParameterBindings.
        /// GenerateHeader runs AFTER body generation in ILGPU's pipeline, so we cannot rely on
        /// GenerateHeader to populate _bodyStructParams. We do the field classification here so
        /// SetupParameterBindings can correctly handle body struct parameters.
        /// </summary>
        /// <summary>
        /// Auto-grouped kernels read their user dimension from <c>_scalar_params[0]</c> (see
        /// <see cref="ScalarPackingEntry.IsUserDim"/>), so every other packed slot starts at 1. All three slot
        /// counters (this scan, SetupParameterBindings, GenerateHeader) must start at <see cref="FirstScalarSlot"/>.
        /// </summary>
        private bool ReservesUserDimSlot => !EntryPoint.IsExplicitlyGrouped && KernelParamOffset > 0;

        /// <summary>
        /// One user-dimension slot PER AXIS: slot 0 = X extent, 1 = Y, 2 = Z. A 2D/3D launch used to pack only the
        /// PRODUCT X*Y(*Z) and emit NO range check at all, so the rounded-up 16x16 dispatch ran threads with
        /// x >= X: on a 33x17 Index2D launch, thread (33, 0) computed y*33 + x = 33 and overwrote element (0, 1)
        /// (CpuLaneLoop_LaneIndependentKernels_ExactAndOnTheLaneLoop, 2026-09-28 ILGPU sweep). A per-axis check
        /// needs every extent.
        /// </summary>
        private int UserDimSlotCount => !ReservesUserDimSlot ? 0 : EntryPoint.IndexType switch
        {
            IndexType.Index2D or IndexType.LongIndex2D => 2,
            IndexType.Index3D or IndexType.LongIndex3D => 3,
            _ => 1,
        };
        private int FirstScalarSlot => UserDimSlotCount + ExplicitIndexSlotCount;

        /// <summary>
        /// The slots of an explicitly grouped kernel's Index1D / Index2D / Index3D first parameter (one per component,
        /// <see cref="ScalarPackingEntry.IsExplicitIndex"/>): the binding layout skips that parameter (KernelParamOffset 1,
        /// the host's runtimeIndexSkip), but its value is the launch's first argument, not the thread's index (it was
        /// global_id.x until 2026-12-01). 0 for every other kernel, so their slots are unchanged.
        /// </summary>
        private int ExplicitIndexSlotCount
        {
            get
            {
                if (!EntryPoint.IsExplicitlyGrouped || KernelParamOffset == 0 || EntryPoint.Parameters.Count == 0)
                    return 0;
                var first = EntryPoint.Parameters[0];
                return first == typeof(Index1D) ? 1 : first == typeof(Index2D) ? 2 : first == typeof(Index3D) ? 3 : 0;
            }
        }

        private void ScanBodyStructParams()
        {
            int paramOffset = KernelParamOffset;
            // Track global scalar slot offset across all params (as GenerateHeader does)
            int globalScalarSlotOffset = FirstScalarSlot;

            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                var elementType = GetBufferElementType(param.ParameterType);
                var wgslType = TypeGenerator[elementType];
                bool isEmuF64 = Backend.EnableF64Emulation && wgslType == "emu_f64";
                bool isEmuI64 = Backend.EnableI64Emulation && (wgslType == "emu_i64" || wgslType == "emu_u64");

                // Body struct detection: structs containing view fields (e.g., ReductionImplementation,
                // InitializerImplementation) must be decomposed into individual bindings.
                //
                // Challenge: ArrayView2D/3D are also structs with view fields but should NOT be decomposed.
                // They use the IsMultiDim / view binding path which matches the runtime's binding layout.
                //
                // Solution: For grid-stride kernels (KernelParamOffset == 0), ALL struct params with view
                // fields are body structs — grid-stride kernels never receive raw ArrayView2D/3D params.
                // For stream kernels (KernelParamOffset > 0), use IsMultiDim to distinguish view wrappers.
                IsMultiDim(param, out var earlyIsMultiDimInit, out _, out _, out _, out _);
                if (param.ParameterType is global::ILGPU.IR.Types.StructureType bodyStructType
                    && IsBodyStruct(bodyStructType)
                    && (KernelParamOffset == 0 || !earlyIsMultiDimInit))
                {
                    var fieldInfos = new List<BodyStructFieldInfo>();
                    string lastViewBindingName = "";
                    int viewMetadataPhase = 0; // 0=idle, 1=after view ptr, 2=after Int64 (expect optional Int8)

                    for (int fi = 0; fi < bodyStructType.NumFields; fi++)
                    {
                        var fieldType = bodyStructType.Fields[fi];
                        bool fieldIsView = IsViewFieldType(fieldType);
                        // Capture before any reset
                        string capturedViewBindingName = lastViewBindingName;

                        // State machine for view metadata detection (see GenerateHeader for full comments)
                        bool isViewMetadata = false;
                        bool isLengthField = false;
                        if (fieldIsView)
                        {
                            viewMetadataPhase = 1;
                        }
                        else if (viewMetadataPhase == 1)
                        {
                            string typeStr = fieldType.ToString();
                            // Only mark as view-length metadata if:
                            // 1. The type is Int64 (view lengths are always Int64), AND
                            // 2. This is NOT the last field in the struct.
                            // Reason: ILGPU's DCE can remove the Output view's Length field when it's
                            // never accessed (e.g., Finish() only writes to Output[0], never reads Output.Length).
                            // When DCE removes Output.Length, the ReducedValue field (e.g., long/ulong) becomes
                            // the field immediately after the Output view ptr — and ReducedValue can also be
                            // Int64! With no next field following it, we can reliably distinguish:
                            // - If last field: it's ReducedValue (user scalar), NOT Output.length
                            // - If not last field: it's the view length (some field follows it)
                            bool isLastField = (fi == bodyStructType.NumFields - 1);
                            if (typeStr.Contains("Int64") && !isLastField)
                            {
                                isViewMetadata = true;
                                isLengthField = true;
                                viewMetadataPhase = 2;
                            }
                            else
                            {
                                viewMetadataPhase = 0;
                                lastViewBindingName = "";
                            }
                        }
                        else if (viewMetadataPhase == 2)
                        {
                            string typeStr = fieldType.ToString();
                            if (typeStr.Contains("Int8"))
                            {
                                isViewMetadata = true;
                                isLengthField = false;
                                viewMetadataPhase = 0;
                                lastViewBindingName = "";
                            }
                            else
                            {
                                viewMetadataPhase = 0;
                                lastViewBindingName = "";
                            }
                        }

                        var info = new BodyStructFieldInfo
                        {
                            FieldIndex = fi,
                            FieldType = fieldType,
                            IsView = fieldIsView,
                            IsScalar = !fieldIsView,
                            IsViewMetadata = isViewMetadata,
                            IsLengthField = isLengthField,
                            BindingName = fieldIsView ? $"param{param.Index}_f{fi}" : "",
                            AssociatedViewBindingName = isViewMetadata ? capturedViewBindingName : "",
                        };
                        fieldInfos.Add(info);

                        if (fieldIsView)
                        {
                            lastViewBindingName = $"param{param.Index}_f{fi}";

                            // Detect packed struct: view field element type is struct with emu field(s)
                            var bsViewElemType = GetBufferElementType(fieldType);
                            if (bsViewElemType is StructureType bsViewStructType)
                            {
                                var bsPsLayout = ComputePackedLayout(bsViewStructType);
                                if (bsPsLayout != null)
                                    _packedStructBSFieldLayouts[(param.Index, fi)] = bsPsLayout;
                            }
                        }
                        else if (!isViewMetadata)
                        {
                            // User scalar field: assign scalar slot
                            var scalarElemType = GetBufferElementType(fieldType);
                            var scalarWgslType = TypeGenerator[scalarElemType];
                            bool fieldIsEmuF64 = Backend.EnableF64Emulation && scalarWgslType == "emu_f64";
                            bool fieldIsEmuI64 = Backend.EnableI64Emulation && (scalarWgslType == "emu_i64" || scalarWgslType == "emu_u64");
                            int slotCount = (fieldIsEmuF64 || fieldIsEmuI64) ? 2 : 1;
                            info.ScalarSlot = globalScalarSlotOffset;
                            globalScalarSlotOffset += slotCount;
                            lastViewBindingName = "";
                        }
                    }
                    _bodyStructParams[param.Index] = fieldInfos;
                }
                else
                {
                    // Non-body-struct param: track if it's a packed scalar
                    IsMultiDim(param, out _, out var isView, out _, out _, out _);
                    bool isStruct = param.ParameterType is global::ILGPU.IR.Types.StructureType && !isView;
                    bool isAtomic = _atomicParameters.Contains(param.Index);
                    bool ownBinding = isView || isStruct || isAtomic;
                    if (!ownBinding)
                    {
                        // This is a packed scalar — advance the slot offset
                        int slotCount = (isEmuF64 || isEmuI64) ? 2 : 1;
                        globalScalarSlotOffset += slotCount;
                    }
                }
            }

            // --- Pre-compute view offset scalar slots ---
            // GenerateHeader (which runs AFTER body generation) will add one scalar slot per
            // buffer/view param for the element offset. We must pre-compute these slot indices
            // here so the body's GetField handler (Field 1) can emit _scalar_params[slot]
            // instead of hardcoded 0. If the dict is empty during body gen, the auto-layout
            // drops the unused _scalar_params binding → bind group layout mismatch.
            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                var elemType = GetBufferElementType(param.ParameterType);
                var wType = TypeGenerator[elemType];
                bool emuF64 = Backend.EnableF64Emulation && wType == "emu_f64";
                bool emuI64 = Backend.EnableI64Emulation && (wType == "emu_i64" || wType == "emu_u64");

                IsMultiDim(param, out _, out var isView, out _, out _, out _);
                bool isStruct = param.ParameterType is global::ILGPU.IR.Types.StructureType && !isView;
                bool isAtomic = _atomicParameters.Contains(param.Index);
                bool ownBinding = isView || isStruct || isAtomic;

                // Body structs are handled separately (their view fields get bindings too)
                IsMultiDim(param, out var isMultiDimCheck, out _, out _, out _, out _);
                bool isBodyStruct = param.ParameterType is global::ILGPU.IR.Types.StructureType bsType2
                    && IsBodyStruct(bsType2)
                    && (KernelParamOffset == 0 || !isMultiDimCheck);

                if (isBodyStruct)
                {
                    // Body struct view fields also need view offset slots.
                    // Allocate a slot for each view field and pre-populate ViewOffsetSlot
                    // so LoadElementAddress (during body generation) can inject the offset.
                    // For packed-struct view fields, also reserve a ViewCountSlot.
                    if (_bodyStructParams.TryGetValue(param.Index, out var bsFields))
                    {
                        foreach (var fieldInfo in bsFields)
                        {
                            if (fieldInfo.IsView)
                            {
                                fieldInfo.ViewOffsetSlot = globalScalarSlotOffset;
                                // Use synthetic param index matching GenerateHeader's encoding
                                int syntheticIdx = (param.Index + 1) * 1000 + fieldInfo.FieldIndex;
                                _viewOffsetScalarSlots[syntheticIdx] = globalScalarSlotOffset;
                                globalScalarSlotOffset++;

                                // EVERY view field gets a true-element-count slot, sent by the host (must match the
                                // GenerateHeader manifest pass in order). arrayLength() is wrong for its length in three
                                // ways: a packed struct's CPU element size differs from its GPU size; packed-4-bit
                                // arrayLength()*8 rounds UP to the word boundary (the FP4/QInt4 radix mis-sort at N=180);
                                // and the binding starts at the 256-byte boundary below the view, so a view not starting
                                // on one read its padding as elements (the 5.4.28 release sweep, 2026-11-11).
                                {
                                    fieldInfo.ViewCountSlot = globalScalarSlotOffset;
                                    // Propagate to associated metadata fields (length field, etc.)
                                    string viewBindName = $"param{param.Index}_f{fieldInfo.FieldIndex}";
                                    foreach (var metaField in bsFields)
                                    {
                                        if (metaField.IsViewMetadata && metaField.AssociatedViewBindingName == viewBindName)
                                            metaField.ViewCountSlot = globalScalarSlotOffset;
                                    }
                                    globalScalarSlotOffset++;
                                }
                            }
                        }
                    }
                    continue;
                }

                if (ownBinding)
                {
                    // This param gets a buffer binding → reserve a view offset slot. EVERY param with its own binding,
                    // as GenerateHeader does (it gives a by-value struct param bound as a buffer an offset slot too):
                    // reserving only for views left every later slot of the body two short in Autolykos2.MineKernel
                    // (header / target are by-value structs), so its winningCount offset and winningNonces count were
                    // read from the wrong slots (invisible while the shifted slots held zero offsets; the 5.4.28 sweep).
                    _viewOffsetScalarSlots[param.Index] = globalScalarSlotOffset;
                    globalScalarSlotOffset++;
                }

                if (ownBinding && isView)
                {

                    // Packed-4-bit (QInt4/QUInt4/FP4) DIRECT view params ALSO reserve a count slot right
                    // after the offset slot - GetViewLength can't use arrayLength*8 for them (rounds up to
                    // the word boundary). MUST match the manifest pass (~2284) in slot order.
                    // Sub-word views (byte, short, Half, BFloat16, FP8) too when the kernel reads their length:
                    // arrayLength() counts the u32 WORDS of the binding, so `words * 4` rounded a byte view's
                    // length up to a multiple of 4 (SpawnDev.Codecs SnappyCompressorGpu, data.IntLength of the last
                    // block: every input whose length % 4 != 0 framed wrong on WebGPU only, 2026-10-26).
                    // ANY element type when the kernel reads the length: the binding starts at the 256-byte boundary
                    // below the view and its size includes that padding, so arrayLength() counted the padding as
                    // elements: a host SubView not starting on a 256-byte boundary read Length too large on WebGPU
                    // only (ContiguousAccess_ScatterAndGather_MatchHost, the 5.4.28 release sweep, 2026-11-11).
                    if ((GetBufferElementType(param.ParameterType) is PrimitiveType dpCntPt
                        && (dpCntPt.BasicValueType == BasicValueType.QInt4
                            || dpCntPt.BasicValueType == BasicValueType.Float4E2M1))
                        || ParamLengthIsRead(param.Index))
                    {
                        _viewCountScalarSlots[param.Index] = globalScalarSlotOffset;
                        globalScalarSlotOffset++;
                    }

                    // Detect packed struct: view element type is a struct with emu-field(s)
                    var psElemType = GetBufferElementType(param.ParameterType);
                    if (psElemType is StructureType psStructType)
                    {
                        var psLayout = ComputePackedLayout(psStructType);
                        if (psLayout != null)
                            _packedStructLayouts[param.Index] = psLayout;
                    }
                }
            }
            _scalarSlotsAfterScan = globalScalarSlotOffset;
        }

        /// <summary>The first scalar slot after every slot <see cref="ScanBodyStructParams"/> reserved.</summary>
        private int _scalarSlotsAfterScan;

        /// <summary>
        /// Direct-param coalesce member -> the scalar slot holding ITS element count, for members whose length the
        /// kernel reads and that got no count slot in <see cref="ScanBodyStructParams"/> (which runs before coalescing is
        /// decided). These slots follow every scanned slot; <c>GenerateHeader</c> adds their manifest entries last.
        /// </summary>
        private readonly Dictionary<int, int> _coalesceCountSlots = new();

        /// <summary>
        /// Gives every direct-param coalesce member whose length is read a true element count. arrayLength() of the
        /// shared binding is the SUM of all members, so `view.Length` of a coalesced input was wrong (silently).
        /// </summary>
        private void ReserveCoalesceMemberCountSlots()
        {
            int next = _scalarSlotsAfterScan;
            foreach (int paramIndex in _directParamCoalesceMembership.Keys.OrderBy(k => k))
            {
                if (_viewCountScalarSlots.ContainsKey(paramIndex) || !ParamLengthIsRead(paramIndex)) continue;
                _coalesceCountSlots[paramIndex] = next++;
            }
        }

        /// <summary>
        /// Decides whether this kernel exceeds WebGPU's maxStorageBuffersPerShaderStage limit
        /// and, if so, coalesces eligible body-struct ArrayView fields into shared bindings
        /// grouped by element type. Sets <see cref="_coalesceGroups"/>, <see cref="_coalesceMembership"/>,
        /// and <see cref="_coalesceLeaders"/>; mutates <see cref="BodyStructFieldInfo.BindingName"/>
        /// for every member so downstream codegen sites emit the shared binding identifier.
        ///
        /// Eligibility — a field qualifies for coalescing when ALL of:
        /// 1. It is an ArrayView field of a body struct (IsView).
        /// 2. It is NOT atomic (atomic bindings need atomic&lt;T&gt; type, can't share with non-atomic).
        /// 3. It is NOT sub-word (i8/i16/Half emulated with packed atomic&lt;u32&gt; layout).
        /// 4. It is NOT a packed-struct view (uses CPU-layout u32 packing — different stride per group).
        /// 5. Element type is i32, u32, f32, emu_i64, emu_u64, or emu_f64 — primitives only.
        ///
        /// Trigger threshold: WebGPU spec minimum maxStorageBuffersPerShaderStage = 8; Chrome
        /// default = 10. We trigger when raw bindings would exceed 10 so kernels under that
        /// limit keep their current shape (no runtime concat overhead). Coalesces the LARGEST
        /// candidate groups first so the trigger shuts off as soon as we drop under the limit.
        /// </summary>
        private void DecideCoalesceGroups()
        {
            // Body-struct coalesce + direct-param coalesce share this method. Either
            // path can fire even when the other has no candidates. (rc.16 direct-param
            // coalesce, 2026-05-05.)
            const int CoalesceTriggerThreshold = 10;

            // Estimate raw binding count had we NOT coalesced. Mirrors the structure of
            // GenerateHeader's emit path. Conservative — overcounts is fine, undercount is not.
            int paramOffset = KernelParamOffset;
            int rawBindings = 0;
            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;
                IsMultiDim(param, out var isMultiDim, out var isView, out _, out var is2D, out var is3D);
                bool isStruct = param.ParameterType is global::ILGPU.IR.Types.StructureType && !isView;
                bool isAtomic = _atomicParameters.Contains(param.Index);

                if (_bodyStructParams.TryGetValue(param.Index, out var bsFields))
                {
                    foreach (var bf in bsFields)
                        if (bf.IsView) rawBindings++;
                }
                else if (isView || isStruct || isAtomic)
                {
                    rawBindings++;
                    if (is2D || is3D) rawBindings++; // stride buffer
                }
            }
            rawBindings += 1;                       // _scalar_params buffer (assume present once any scalar/view-offset slots exist)
            rawBindings += _i64SpinlockParams.Count; // i64 spinlock companion buffers

            if (rawBindings <= CoalesceTriggerThreshold) return;

            // Build candidate groups (paramIdx + element-type key) and pick which to coalesce.
            // Sort candidates by member count descending — coalescing the largest groups first
            // reduces binding count fastest.
            var candidates = new List<(int paramIdx, string typeKey, string wgslType, int stride, List<BodyStructFieldInfo> members)>();
            foreach (var kvp in _bodyStructParams)
            {
                int paramIdx = kvp.Key;
                var bsFields = kvp.Value;
                var buckets = new Dictionary<string, (string wgslType, int stride, List<BodyStructFieldInfo> members)>();
                foreach (var bf in bsFields)
                {
                    if (!bf.IsView) continue;
                    if (_bodyStructAtomicFields.Contains((paramIdx, bf.FieldIndex))) continue;
                    // Output body-struct view fields MUST be excluded from coalesce.
                    // See ScanForBodyStructOutputs comment.
                    if (_bodyStructOutputFields.Contains((paramIdx, bf.FieldIndex))) continue;
                    int synthIdx = (paramIdx + 1) * 1000 + bf.FieldIndex;
                    if (_subWordParams.ContainsKey(synthIdx)) continue;
                    if (_packedStructBSFieldLayouts.ContainsKey((paramIdx, bf.FieldIndex))) continue;

                    var elemType = GetBufferElementType(bf.FieldType);

                    // Sub-word body-struct fields (Int8/Int16/UInt8/UInt16/Half) MUST be
                    // excluded from coalesce. Their backing storage is `array<atomic<u32>>`
                    // (packed sub-word — needs RMW semantics for thread-safe stores). The
                    // coalesce path emits a plain `array<i32>` (non-atomic) binding which
                    // would mismatch the per-load `atomicLoad(&binding[idx])` emit produced
                    // for sub-word reads → WGSL "no matching call to atomicLoad(ptr<storage,
                    // i32, read_write>)". `_subWordParams` is populated during GenerateHeader
                    // which runs AFTER `DecideCoalesceGroups`, so the dict-based check above
                    // never matches body-struct sub-word fields. Detect them here directly
                    // from the IR element type. Surfaced 2026-05-04 by Tuvok's SilkBodyStructShape
                    // (6 short + 9 int) — the int-coalesce bucket caught the shorts because
                    // BasicValueType.Int16 maps to "i32" in TypeGenerator (WGSL has no i16).
                    if (elemType is PrimitiveType subWordCheck)
                    {
                        var bvt = subWordCheck.BasicValueType;
                        if (bvt == BasicValueType.Int8 || bvt == BasicValueType.Int16
                            || bvt == BasicValueType.Float16)
                            continue;
                    }

                    var wgslElem = TypeGenerator[elemType];
                    bool isEmuF64Field = Backend.EnableF64Emulation && wgslElem == "emu_f64";
                    bool isEmuI64Field = Backend.EnableI64Emulation && (wgslElem == "emu_i64" || wgslElem == "emu_u64");
                    string typeKey;
                    string bindingType;
                    int stride;
                    if (isEmuF64Field)      { typeKey = "u32_emu_f64"; bindingType = "u32"; stride = 2; }
                    else if (isEmuI64Field) { typeKey = "u32_emu_i64"; bindingType = "u32"; stride = 2; }
                    else if (wgslElem == "i32" || wgslElem == "u32" || wgslElem == "f32")
                    {
                        typeKey = wgslElem; bindingType = wgslElem; stride = 1;
                    }
                    else
                    {
                        continue; // unsupported element type for coalesce in v1
                    }

                    if (!buckets.TryGetValue(typeKey, out var bucket))
                    {
                        bucket = (bindingType, stride, new List<BodyStructFieldInfo>());
                        buckets[typeKey] = bucket;
                    }
                    bucket.members.Add(bf);
                }
                foreach (var bucketKvp in buckets)
                {
                    var bucket = bucketKvp.Value;
                    if (bucket.members.Count < 2) continue; // only coalesce when 2+ siblings would share
                    candidates.Add((paramIdx, bucketKvp.Key, bucket.wgslType, bucket.stride, bucket.members));
                }
            }

            // Sort candidates by potential savings (member count - 1 = bindings eliminated) descending.
            candidates.Sort((a, b) => (b.members.Count - 1).CompareTo(a.members.Count - 1));

            int currentBindings = rawBindings;
            foreach (var cand in candidates)
            {
                if (currentBindings <= CoalesceTriggerThreshold) break;
                string bindingName = $"param{cand.paramIdx}_{cand.typeKey.Replace("_", "")}_coalesced";
                var group = new CoalesceGroupEntry
                {
                    BodyStructParamIndex = cand.paramIdx,
                    ElementTypeKey = cand.typeKey,
                    BindingName = bindingName,
                    ElementWordsPerSlot = cand.stride,
                    BindingWgslType = cand.wgslType,
                };
                bool first = true;
                foreach (var bf in cand.members)
                {
                    bf.BindingName = bindingName;
                    group.MemberFieldIndices.Add(bf.FieldIndex);
                    _coalesceMembership[(cand.paramIdx, bf.FieldIndex)] = group;
                    if (first) { _coalesceLeaders.Add((cand.paramIdx, bf.FieldIndex)); first = false; }
                }
                _coalesceGroups.Add(group);
                // Each coalesced group eliminates (members - 1) bindings.
                currentBindings -= (cand.members.Count - 1);

                if (WebGPUBackend.VerboseLogging)
                    WebGPUBackend.Log($"[WGSL-Coalesce] Grouped {cand.members.Count} fields of param{cand.paramIdx} ({cand.typeKey}) into '{bindingName}' — bindings now {currentBindings}");
            }

            // ---------------------- Direct-param coalesce ----------------------
            // After body-struct coalesce decisions, scan direct ArrayView kernel
            // parameters and group same-typed input-only params into shared bindings.
            // Eligibility — a direct param qualifies when ALL of:
            //   1. It is an ArrayView / View-type param (single AddressSpaceType, not multi-dim).
            //   2. It is NOT atomic.
            //   3. It is NOT emulated 64-bit (Int64/Float64) for v1/v2 — those need stride=2 emit
            //      that the existing direct-param LEA path doesn't yet thread through.
            //   4. The kernel does NOT WRITE to it (per _directParamOutputs from
            //      ScanForBodyStructOutputs).
            //   5. Its ViewType is not multi-dim (ArrayView2D/3D need stride buffers).
            //
            // v1 (rc.16 2026-05-05): i32/u32/f32 — single binding type per group, stride=1.
            // v2 (rc.16 2026-05-05): sub-word (Int8/UInt8/Int16/UInt16/Float16) — shared
            //   `array<atomic<u32>>` binding per element-byte-size+sign, with each member's
            //   element offset stored in `_scalar_params[voSlot]`. The Load/Store path uses
            //   the leader's BindingName via `_subWordBodyStructBindingNames` (same dict that
            //   serves body-struct sub-word coalesce members).
            //
            // We trigger only when raw bindings still exceed the threshold after
            // body-struct coalesce. Mirrors the body-struct path: largest savings first.
            if (currentBindings <= CoalesceTriggerThreshold) return;

            var directCandidates = new List<(string typeKey, string wgslType, int stride, bool isSubWord, int subWordElemSize, bool subWordIsFloat16, List<global::ILGPU.IR.Values.Parameter> members)>();
            var directBuckets = new Dictionary<string, (string wgslType, int stride, bool isSubWord, int subWordElemSize, bool subWordIsFloat16, List<global::ILGPU.IR.Values.Parameter> members)>();
            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;
                // Skip body-struct params (already handled above).
                if (_bodyStructParams.ContainsKey(param.Index)) continue;
                IsMultiDim(param, out var isMultiDim, out var isViewParam, out _, out var is2D, out var is3D);
                if (!isViewParam || is2D || is3D) continue;
                if (_atomicParameters.Contains(param.Index)) continue;
                if (_directParamOutputs.Contains(param.Index)) continue;

                var elemType = GetBufferElementType(param.ParameterType);
                if (elemType is not PrimitiveType ept) continue;
                // Emu-64 still excluded (needs stride=2 emit).
                if (ept.BasicValueType == BasicValueType.Int64
                    || ept.BasicValueType == BasicValueType.Float64) continue;

                string typeKey;
                string bindingType;
                int stride;
                bool isSubWord = false;
                int subWordElemSize = 0;
                bool subWordIsFloat16 = false;

                // Check sub-word FIRST — TypeGenerator maps Int8/Int16 to "i32" and "f16"
                // emulated maps to "f32", so falling through to wgslElem checks would
                // mis-route sub-word ArrayViews into the i32/f32 path. v2 routes them to
                // the sub-word path via BasicValueType + emulation flag.
                switch (ept.BasicValueType)
                {
                    case BasicValueType.Int8:
                        typeKey = "swi8"; subWordElemSize = 1; isSubWord = true;
                        bindingType = "atomic<u32>"; stride = 1;
                        break;
                    case BasicValueType.Int16:
                        typeKey = "swi16"; subWordElemSize = 2; isSubWord = true;
                        bindingType = "atomic<u32>"; stride = 1;
                        break;
                    case BasicValueType.Float16:
                        // Native f16 (shader-f16 enabled) uses `array<f16>` storage and
                        // would bucket like a non-sub-word type (`array<f16>` is a valid
                        // WGSL storage type). We don't currently bucket f16 native — fall
                        // through to the wgslElem check below where it'll skip (TypeGenerator
                        // returns "f16" not in our v1 set). Emulated f16 (the common path
                        // when shader-f16 isn't supported) goes through atomic<u32> packed
                        // storage like Int8/Int16.
                        if (!Backend.HasShaderF16)
                        {
                            typeKey = "swf16"; subWordElemSize = 2; isSubWord = true;
                            subWordIsFloat16 = true;
                            bindingType = "atomic<u32>"; stride = 1;
                            break;
                        }
                        continue; // native f16 not supported in v2 yet
                    case BasicValueType.BFloat16:
                        // bfloat16: always emulated (no native WGSL bf16). Reuse the 2-byte
                        // sub-word storage classification; the "swbf16" typeKey keeps it in its
                        // own coalesce bucket so the Add below routes it to _subWordBFloat16Params.
                        typeKey = "swbf16"; subWordElemSize = 2; isSubWord = true;
                        subWordIsFloat16 = true;
                        bindingType = "atomic<u32>"; stride = 1;
                        break;
                    case BasicValueType.Float8E4M3:
                        // FP8 always emulated (no native WGSL fp8) - 1-byte packed, 4 per word.
                        // Own bucket so the registration routes it to _subWordFloat8Params (the
                        // _e4m3_to_f32/_f32_to_e4m3 conversion path at load/store).
                        typeKey = "swfp8e4m3"; subWordElemSize = 1; isSubWord = true;
                        bindingType = "atomic<u32>"; stride = 1;
                        break;
                    case BasicValueType.Float8E5M2:
                        typeKey = "swfp8e5m2"; subWordElemSize = 1; isSubWord = true;
                        bindingType = "atomic<u32>"; stride = 1;
                        break;
                    case BasicValueType.Float4E2M1:
                        // FP4 always emulated (no native WGSL fp4) - 1-byte packed, 4 per word,
                        // E2M1 code in the low nibble. Own bucket routes to _subWordFloat4Params
                        // (the _e2m1_to_f32/_f32_to_e2m1 conversion path at load/store).
                        typeKey = "swfp4"; subWordElemSize = 1; isSubWord = true;
                        bindingType = "atomic<u32>"; stride = 1;
                        break;
                    default:
                        {
                            var wgslElem = TypeGenerator[elemType];
                            if (wgslElem == "i32" || wgslElem == "u32" || wgslElem == "f32")
                            {
                                // v1 path — same WGSL type per group, no atomic, plain `array<i32|u32|f32>`.
                                typeKey = wgslElem; bindingType = wgslElem; stride = 1;
                            }
                            else
                            {
                                continue; // unsupported element type
                            }
                            break;
                        }
                }

                if (!directBuckets.TryGetValue(typeKey, out var bucket))
                {
                    bucket = (bindingType, stride, isSubWord, subWordElemSize, subWordIsFloat16, new List<global::ILGPU.IR.Values.Parameter>());
                    directBuckets[typeKey] = bucket;
                }
                bucket.members.Add(param);
            }
            // BasicValueType doesn't have separate UInt8/UInt16 cases — sub-word unsigned ArrayViews
            // surface as Int8/Int16 + a sign flag elsewhere. The existing sub-word direct-param
            // machinery (_subWordParams + _subWordFloat16Params) keys by IR param index, so
            // signedness is handled in Load codegen via the IR's target type, not by the bucket.
            // For coalesce purposes Int8/UInt8 share `swi8` bucket since storage layout is identical
            // (1 byte per element packed into atomic<u32>). Same for Int16/UInt16 → `swi16`.
            foreach (var bucketKvp in directBuckets)
            {
                var bucket = bucketKvp.Value;
                if (bucket.members.Count < 2) continue;
                directCandidates.Add((bucketKvp.Key, bucket.wgslType, bucket.stride, bucket.isSubWord, bucket.subWordElemSize, bucket.subWordIsFloat16, bucket.members));
            }
            directCandidates.Sort((a, b) => (b.members.Count - 1).CompareTo(a.members.Count - 1));

            foreach (var cand in directCandidates)
            {
                if (currentBindings <= CoalesceTriggerThreshold) break;
                string bindingName = $"param_direct_{cand.typeKey.Replace("_", "")}_coalesced";
                var group = new CoalesceGroupEntry
                {
                    BodyStructParamIndex = -1,
                    IsDirectParam = true,
                    IsSubWord = cand.isSubWord,
                    SubWordElementByteSize = cand.subWordElemSize,
                    ElementTypeKey = cand.typeKey,
                    BindingName = bindingName,
                    ElementWordsPerSlot = cand.stride,
                    BindingWgslType = cand.wgslType,
                };
                bool first = true;
                foreach (var p in cand.members)
                {
                    group.MemberDirectParamIndices.Add(p.Index);
                    _directParamCoalesceMembership[p.Index] = group;
                    if (first) { _directParamCoalesceLeaders.Add(p.Index); first = false; }

                    // For sub-word groups, register each member with the existing sub-word
                    // direct-param machinery so Load/Store finds the leader's binding name
                    // and the correct element byte size. _subWordFloat16Params tags Float16
                    // members for the _f16_to_f32 / _f32_to_f16 conversion path.
                    if (cand.isSubWord)
                    {
                        _subWordParams[p.Index] = cand.subWordElemSize;
                        if (cand.subWordIsFloat16)
                        {
                            // "swbf16" bucket = bfloat16 (different conversion helper at load/store).
                            if (cand.typeKey == "swbf16") _subWordBFloat16Params.Add(p.Index);
                            else _subWordFloat16Params.Add(p.Index);
                        }
                        // FP8 buckets (1-byte, 4 per word) - route to the _e4m3/_e5m2 conversion path.
                        else if (cand.typeKey == "swfp8e4m3") _subWordFloat8Params[p.Index] = true;
                        else if (cand.typeKey == "swfp8e5m2") _subWordFloat8Params[p.Index] = false;
                        // FP4 bucket (1-byte, 4 per word, nibble) - route to the _e2m1 conversion path.
                        else if (cand.typeKey == "swfp4") _subWordFloat4Params.Add(p.Index);
                        _subWordBodyStructBindingNames[p.Index] = bindingName;
                    }
                }
                _coalesceGroups.Add(group);
                currentBindings -= (cand.members.Count - 1);

                if (WebGPUBackend.VerboseLogging)
                    WebGPUBackend.Log($"[WGSL-Coalesce] Grouped {cand.members.Count} direct {(cand.isSubWord ? "sub-word " : "")}params [{string.Join(",", cand.members.ConvertAll(p => p.Index))}] ({cand.typeKey}) into '{bindingName}' — bindings now {currentBindings}");
            }
        }

        /// <summary>
        /// Value of a packed-struct field that is NOT emulated 64-bit, read from its u32 word. A sub-word
        /// field (byte / short) is extracted zero-extended - the backend's register convention for
        /// sub-word values; a signed use re-extends at its widening convert.
        /// </summary>
        private static string PackedFieldFromWord(string wordRef, PackedStructFieldInfo field)
        {
            if (field.BitWidth < 32)
            {
                uint mask = (1u << field.BitWidth) - 1u;
                string raw = $"(({wordRef} >> {field.BitShift}u) & {mask}u)";
                return field.WgslType == "i32" ? $"i32({raw})" : raw;
            }
            return field.WgslType switch
            {
                "i32" => $"bitcast<i32>({wordRef})",
                "f32" => $"bitcast<f32>({wordRef})",
                "bool" => $"bool({wordRef})",
                _ => wordRef, // u32
            };
        }

        /// <summary>
        /// Value of a field of a BYTE-ADDRESSED packed struct (see <see cref="PackedStructFieldInfo.ByteAddressed"/>)
        /// at byte index <paramref name="byteIdx"/> of the atomic&lt;u32&gt; binding <paramref name="binding"/>.
        /// </summary>
        private static string ByteAddressedFieldLoad(string binding, string byteIdx, PackedStructFieldInfo field)
        {
            uint mask = (1u << field.BitWidth) - 1u;
            string raw = $"((atomicLoad(&(*{binding})[u32({byteIdx}) >> 2u]) >> ((u32({byteIdx}) & 3u) * 8u)) & {mask}u)";
            return field.WgslType == "i32" ? $"i32({raw})" : raw;
        }

        /// <summary>
        /// Statements storing a field of a BYTE-ADDRESSED packed struct: neighbouring ELEMENTS share its u32
        /// word, so the field's bits are replaced in one atomic step (<see cref="WGSLCodeGenerator.SubWordAtomicStore"/>).
        /// </summary>
        private static string ByteAddressedFieldStore(string binding, string byteIdx, PackedStructFieldInfo field, string value)
        {
            uint mask = (1u << field.BitWidth) - 1u;
            string word = $"&(*{binding})[u32({byteIdx}) >> 2u]";
            string shift = $"((u32({byteIdx}) & 3u) * 8u)";
            string asU32 = field.WgslType == "i32" ? $"bitcast<u32>({value})" : value;
            return SubWordAtomicStore(word, mask.ToString(System.Globalization.CultureInfo.InvariantCulture), shift, asU32);
        }

        /// <summary>
        /// Statement storing a NOT emulated 64-bit packed-struct field into its u32 word. A sub-word field
        /// replaces only its own bits (read-modify-write of the element's own word - no other thread's
        /// element shares it, since such a struct's size is a multiple of 8).
        /// </summary>
        private static string PackedFieldToWord(string wordRef, PackedStructFieldInfo field, string value)
        {
            string asU32 = field.WgslType switch
            {
                "i32" or "f32" => $"bitcast<u32>({value})",
                "bool" => $"select(0u, 1u, {value})",
                _ => value,
            };
            if (field.BitWidth < 32)
            {
                uint mask = (1u << field.BitWidth) - 1u;
                uint keep = ~(mask << field.BitShift);
                return $"{wordRef} = ({wordRef} & {keep}u) | (({asU32} & {mask}u) << {field.BitShift}u);";
            }
            return $"{wordRef} = {asU32};";
        }

        // Binding index -> ScalarPackingEntry.ViewElementWords, set where the binding is declared
        private readonly Dictionary<int, int> _bindingElementWords = new();

        /// <summary>
        /// The u32 words of one element of a view the shader indexes by whole elements (<c>array&lt;vec4&lt;f32&gt;&gt;</c>, <c>array&lt;struct&gt;</c>,
        /// <c>array&lt;vec2&lt;i32&gt;&gt;</c>): the address is offset slot + index, so the host must send that view's offset in elements. 1 for every other
        /// view: 32-bit elements, and emulated 64-bit and packed struct elements, whose shader code multiplies the index alone.
        /// </summary>
        private int WordsPerIndexedElement(TypeNode elementType, string bindingWgslType) =>
            elementType is StructureType && elementType.Size > 4 && elementType.Size % 4 == 0 && bindingWgslType == TypeGenerator[elementType]
                ? elementType.Size / 4 : 1;

        /// <summary>
        /// Computes the packed u32 layout for a struct type whose fields include emulated 64-bit types.
        /// Returns null if the struct does not contain any emulated 64-bit fields, or if any field
        /// has an unsupported type that cannot be packed into u32 slots.
        /// </summary>
        private List<PackedStructFieldInfo>? ComputePackedLayout(StructureType structType)
        {
            // Field offsets and the element size come from ILGPU's layout, which matches the managed
            // struct the host uploads byte for byte - alignment padding included. Packing fields back
            // to back put { int A; long B; } 's B at word 1 instead of word 2 (and every later field
            // one word early); summing field widths for the stride dropped trailing padding.
            var fields = new List<PackedStructFieldInfo>();
            bool hasEmuField = false, hasSubWordField = false, hasSubWordNonInt = false;
            for (int fi = 0; fi < structType.NumFields; fi++)
            {
                var fieldType = structType.Fields[fi];
                string wgslType = TypeGenerator[fieldType];
                bool isEmuF64 = Backend.EnableF64Emulation && wgslType == "emu_f64";
                bool isEmuI64u64 = Backend.EnableI64Emulation &&
                                   (wgslType == "emu_i64" || wgslType == "emu_u64");
                if (isEmuF64 || isEmuI64u64)
                    hasEmuField = true;
                else if (wgslType != "i32" && wgslType != "u32" && wgslType != "f32")
                {
                    // Nested struct or unsupported type — skip packed treatment for safety
                    if (fieldType is StructureType || fieldType.Size >= 4)
                        return null;
                }
                if (fieldType is not StructureType && fieldType.Size < 4)
                {
                    hasSubWordField = true;
                    if (!(fieldType is PrimitiveType swpt &&
                          (swpt.BasicValueType == BasicValueType.Int8 || swpt.BasicValueType == BasicValueType.Int16)))
                        hasSubWordNonInt = true;
                }
            }
            // A struct with a byte / short field must be packed too: WGSL widens such a field to i32, so
            // a plain array<struct> had a different stride and offsets from the host bytes
            // ({ byte; sbyte; short; byte; } is 6 bytes on the host, 16 in WGSL).
            if (!hasEmuField && !hasSubWordField)
                return null;
            // A Half / BFloat16 / FP8 / 4-bit field (a radix-sort pair key, say) keeps the native WGSL
            // struct path when there is no 64-bit field: the packed path has no f16/fp8/nibble conversion
            // for struct fields. Those buffers are consistent GPU-side (the radix pairs are GPU-internal),
            // but their WGSL layout is NOT the host's - uploading or reading such a struct buffer from the
            // host is not supported on WebGPU.
            if (hasSubWordNonInt && !hasEmuField)
                return null;
            bool byteAddressed = structType.Size % 4 != 0;

            for (int fi = 0; fi < structType.NumFields; fi++)
            {
                var fieldType = structType.Fields[fi];
                string wgslType = TypeGenerator[fieldType];
                bool isEmuF64 = Backend.EnableF64Emulation && wgslType == "emu_f64";
                bool isEmuI64u64 = Backend.EnableI64Emulation &&
                                   (wgslType == "emu_i64" || wgslType == "emu_u64");
                int byteOffset = structType.GetOffset(new FieldAccess(fi));
                int size = fieldType.Size;
                bool subWordInt = size < 4 && fieldType is PrimitiveType spt &&
                    (spt.BasicValueType == BasicValueType.Int8 || spt.BasicValueType == BasicValueType.Int16);
                if ((size >= 4 && (byteOffset % 4 != 0 || byteAddressed)) || (size < 4 && !subWordInt))
                    throw new NotSupportedException(
                        $"WebGPU: a struct buffer element with 64-bit fields cannot hold field {fi} ({wgslType}, " +
                        $"{size} bytes at byte {byteOffset} of a {structType.Size}-byte struct) - such structs are " +
                        "addressed as u32 words; 16/8-bit float fields (Half, BFloat16, FP8) are not supported there. " +
                        "Widen the field to float.");

                fields.Add(new PackedStructFieldInfo
                {
                    WgslType = wgslType,
                    U32Offset = byteOffset / 4,
                    U32Count = isEmuF64 || isEmuI64u64 ? 2 : 1,
                    StrideU32s = structType.Size / 4,
                    BitShift = size < 4 ? (byteOffset % 4) * 8 : 0,
                    BitWidth = isEmuF64 || isEmuI64u64 ? 64 : Math.Min(size, 4) * 8,
                    ByteOffset = byteOffset,
                    ElemBytes = structType.Size,
                    ByteAddressed = byteAddressed,
                    IsEmuF64 = isEmuF64,
                    IsEmuI64OrU64 = isEmuI64u64,
                });
            }
            return fields;
        }


        /// <summary>
        /// Resolves a value to a parameter, also tracking if the access goes through a GetField
        /// on a body struct. Returns true if resolved, with fieldIdx=-1 for direct param access
        /// or fieldIdx>=0 for a field of a body struct.
        /// </summary>
        private bool ResolveToParameterWithFieldChain(Value target, out global::ILGPU.IR.Values.Parameter? param, out int fieldIdx)
        {
            param = null;
            fieldIdx = -1;
            var current = target;
            int lastFieldIdx = -1;
            while (current != null)
            {
                if (current is global::ILGPU.IR.Values.Parameter p)
                {
                    param = p;
                    fieldIdx = lastFieldIdx;
                    return true;
                }
                if (current is global::ILGPU.IR.Values.LoadElementAddress lea)
                {
                    current = lea.Source;
                    continue;
                }
                if (current is global::ILGPU.IR.Values.GetField gf)
                {
                    lastFieldIdx = gf.FieldSpan.Index;
                    current = gf.ObjectValue;
                    continue;
                }
                if (current is global::ILGPU.IR.Values.AddressSpaceCast cast)
                {
                    current = cast.Value;
                    continue;
                }
                // A pointer into a sub-view belongs to the parameter the sub-view was cut from: an atomic through
                // `var s = counts.SubView(4, 8); Atomic.Add(ref s[i], 1)` was not seen by the atomic scan, the binding
                // was declared non-atomic and shader creation failed ("atomic operation is done on a pointer to a
                // non-atomic"; Atomic_ThroughInKernelSubView_MatchesOracle).
                if (current is global::ILGPU.IR.Values.SubViewValue subView)
                {
                    current = subView.Source.Resolve();
                    continue;
                }
                // an alignment hint is the same view or pointer
                if (current is AsAligned aligned)
                {
                    current = aligned.Source.Resolve();
                    continue;
                }
                break;
            }
            // Fallback: use original ResolveToParameter
            param = ResolveToParameter(target) as global::ILGPU.IR.Values.Parameter;
            return param != null;
        }

        #region Views chosen at run time

        // A select or phi whose value is a VIEW (`var b = c ? x.SubView(0, n) : x.SubView(1, n - 1);`, or a view assigned in
        // both arms of a branch) has no WGSL form: a sub-view is an alias of its root binding whose offset is applied where
        // it is indexed, and WGSL has neither pointer variables nor select() of pointers (the old output, "unexpected
        // argument type for `select` call" / "cannot convert ptr to i32", failed shader creation). Every such view whose
        // arms all reach ONE root view is lowered to an element offset `<v>_vo` (and, when its length is read, a length
        // `<v>_vl`) relative to that root; indexing it adds the offset and continues with the root, so the root keeps all
        // of its own handling (offset slot, sub-word packing, coalesce, body-struct field). Arms that reach different
        // buffers cannot be expressed and are refused at compile time.

        /// <summary>Each view-typed select / phi of this kernel -> its one root view.</summary>
        private readonly Dictionary<Value, Value> _chosenViewRoots = new();

        /// <summary>The chosen views whose length is read (directly, or through a chosen view built from them).</summary>
        private readonly HashSet<Value> _chosenViewNeedsLength = new();

        /// <summary>The WGSL type of a view length (<c>GetViewLength</c>'s type).</summary>
        private string _chosenViewLengthType = "i32";

        private static bool IsChosenViewCandidate(Value value) =>
            value.Type is ViewType && (value is global::ILGPU.IR.Values.Predicate || value is PhiValue);

        /// <summary>The identity of a root view: a parameter, a body-struct field of one, or the value itself.</summary>
        private static object ViewRootKey(Value root) =>
            root is GetField gf && gf.ObjectValue.Resolve() is global::ILGPU.IR.Values.Parameter p
                ? (p, gf.FieldSpan.Index)
                : root;

        private static void CollectViewRoots(Value value, HashSet<Value> visiting, Dictionary<object, Value> roots)
        {
            value = StripViewCasts(value);
            while (value is global::ILGPU.IR.Values.SubViewValue sv) value = StripViewCasts(sv.Source);
            if (IsChosenViewCandidate(value))
            {
                if (!visiting.Add(value)) return; // a loop passing the view to itself adds no root
                if (value is global::ILGPU.IR.Values.Predicate pred)
                {
                    CollectViewRoots(pred.TrueValue, visiting, roots);
                    CollectViewRoots(pred.FalseValue, visiting, roots);
                }
                else
                {
                    foreach (var node in ((PhiValue)value).Nodes)
                        CollectViewRoots(node.Resolve(), visiting, roots);
                }
                return;
            }
            roots.TryAdd(ViewRootKey(value), value);
        }

        /// <summary>
        /// Records every view-typed select / phi with its root (<see cref="_chosenViewRoots"/>) and which of them need a
        /// length. Runs before any code is generated.
        /// </summary>
        private void ScanChosenViews()
        {
            foreach (var block in Method.Blocks)
            {
                foreach (var entry in block)
                {
                    var value = entry.Value;
                    if (!IsChosenViewCandidate(value)) continue;
                    var roots = new Dictionary<object, Value>();
                    CollectViewRoots(value, new HashSet<Value>(), roots);
                    if (roots.Count != 1)
                        throw new UnsupportedKernelFeatureException(
                            $"a view chosen at run time between {roots.Count} different buffers in kernel '{Method.Name}'",
                            global::ILGPU.Runtime.AcceleratorType.WebGPU,
                            "WGSL cannot select or merge pointers to different bindings. Index each buffer in its own branch, " +
                            "or choose between sub-views of ONE view (supported: the choice becomes an offset into that view).");
                    _chosenViewRoots[value] = roots.Values.First();
                }
            }
            if (_chosenViewRoots.Count == 0) return;
            foreach (var block in Method.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is global::ILGPU.IR.Values.GetViewLength gvl && _chosenViewRoots.ContainsKey(StripViewCasts(gvl.View)))
                    {
                        _chosenViewLengthType = TypeGenerator[gvl.Type];
                        MarkChosenViewNeedsLength(gvl.View);
                    }
                }
            }
        }

        private void MarkChosenViewNeedsLength(Value value)
        {
            value = StripViewCasts(value);
            if (!_chosenViewRoots.ContainsKey(value) || !_chosenViewNeedsLength.Add(value)) return;
            if (value is global::ILGPU.IR.Values.Predicate pred)
            {
                MarkChosenViewNeedsLength(pred.TrueValue);
                MarkChosenViewNeedsLength(pred.FalseValue);
            }
            else
            {
                foreach (var node in ((PhiValue)value).Nodes)
                    MarkChosenViewNeedsLength(node.Resolve());
            }
        }

        /// <summary>The offset (relative to its source view) of <paramref name="sv"/> as an i32 WGSL expression.</summary>
        private string SubViewOffsetExpr(global::ILGPU.IR.Values.SubViewValue sv)
        {
            var svOffsetVar = Load(sv.Offset);
            bool svOffsetIsEmuI64 = Backend.EnableI64Emulation
                && sv.Offset.Resolve().BasicValueType == BasicValueType.Int64;
            return svOffsetIsEmuI64 ? $"i64_to_i32({svOffsetVar})" : $"{svOffsetVar}";
        }

        /// <summary>The offset ("vo") or length ("vl") variable of the chosen view <paramref name="view"/>.</summary>
        private string ChosenViewVar(Value view, string suffix) => $"{Load(view).Name}_{suffix}";

        /// <summary>The element offset of <paramref name="view"/> relative to its chosen-view root, as an i32 expression.</summary>
        private string ChosenViewOffsetExpr(Value view)
        {
            view = StripViewCasts(view);
            if (view is global::ILGPU.IR.Values.SubViewValue sv)
                return $"(({SubViewOffsetExpr(sv)}) + ({ChosenViewOffsetExpr(sv.Source)}))";
            if (_chosenViewRoots.ContainsKey(view))
                return ChosenViewVar(view, "vo");
            return "0";
        }

        /// <summary>The element count of <paramref name="view"/> (an arm of a chosen view) as a WGSL expression.</summary>
        private string ChosenViewLengthExpr(Value view)
        {
            view = StripViewCasts(view);
            if (view is global::ILGPU.IR.Values.SubViewValue sv)
            {
                // SubView(int, int) and SubView(long, long) give an i32 or a 64-bit length operand
                string length = Load(sv.Length).ToString();
                bool lengthIs64 = sv.Length.Resolve().BasicValueType == BasicValueType.Int64;
                bool wants64 = _chosenViewLengthType == "emu_i64" || _chosenViewLengthType == "emu_u64";
                if (Backend.EnableI64Emulation && wants64 && !lengthIs64) return $"i64_from_i32({length})";
                if (Backend.EnableI64Emulation && !wants64 && lengthIs64) return $"i64_to_i32({length})";
                return length;
            }
            if (_chosenViewRoots.ContainsKey(view))
                return ChosenViewVar(view, "vl");
            if (view is global::ILGPU.IR.Values.Parameter param && param.Index >= KernelParamOffset)
                return ParamViewLengthExpr(param, _chosenViewLengthType);
            throw new UnsupportedKernelFeatureException(
                $"the length of a view chosen at run time from a {view.GetType().Name} in kernel '{Method.Name}'",
                global::ILGPU.Runtime.AcceleratorType.WebGPU,
                "Read the length before choosing the view, or choose between sub-views of a kernel parameter.");
        }

        /// <summary>Declares chosen-view variable <paramref name="name"/> at function scope (assigned where it is chosen).</summary>
        private void DeclareChosenViewVar(string name, string type)
        {
            if (!declaredVariables.Add(name)) return;
            if (_useDeferredDeclarations)
                _deferredVarDeclarations.Add($"    var {name} : {type};");
            else if (IsStateMachineActive)
                VariableBuilder.AppendLine($"    var {name} : {type};");
            else
                AppendLine($"var {name} : {type};");
        }

        /// <summary>A select of views: selects the offset (and length) into the one root view.</summary>
        public override void GenerateCode(global::ILGPU.IR.Values.Predicate value)
        {
            if (!_chosenViewRoots.ContainsKey(value))
            {
                base.GenerateCode(value);
                return;
            }
            var cond = Load(value.Condition);
            string vo = ChosenViewVar(value, "vo");
            DeclareChosenViewVar(vo, "i32");
            AppendLine($"{vo} = select({ChosenViewOffsetExpr(value.FalseValue)}, {ChosenViewOffsetExpr(value.TrueValue)}, {cond});");
            if (_chosenViewNeedsLength.Contains(value))
            {
                string vl = ChosenViewVar(value, "vl");
                DeclareChosenViewVar(vl, _chosenViewLengthType);
                AppendLine($"{vl} = select({ChosenViewLengthExpr(value.FalseValue)}, {ChosenViewLengthExpr(value.TrueValue)}, {cond});");
            }
        }

        /// <summary>A phi of views: each edge assigns the offset (and length) of its operand into the one root view.</summary>
        protected override bool TryAddChosenViewPhiCopies(PhiValue phi, Value source, List<(string Target, string Source)> viewCopies)
        {
            if (!_chosenViewRoots.ContainsKey(phi)) return false;
            string vo = ChosenViewVar(phi, "vo");
            DeclareChosenViewVar(vo, "i32");
            viewCopies.Add((vo, ChosenViewOffsetExpr(source)));
            if (_chosenViewNeedsLength.Contains(phi))
            {
                string vl = ChosenViewVar(phi, "vl");
                DeclareChosenViewVar(vl, _chosenViewLengthType);
                viewCopies.Add((vl, ChosenViewLengthExpr(source)));
            }
            return true;
        }

        #endregion

        /// <summary>
        /// Every parameter a store / atomic TARGET (or a pointer argument) may point into, each with the body-struct field
        /// index on its path (-1 = the parameter's own view). Walks element and field addresses, sub-views, views, casts,
        /// and every source of a phi or select.
        /// </summary>
        /// <remarks>
        /// The write scans that decide what a kernel never writes (direct-param coalesce gathers such params into one
        /// COPIED binding; Float16 atomic elision) used <see cref="ResolveToParameterWithFieldChain"/>, which stops at a
        /// <c>SubViewValue</c>. A kernel that wrote a parameter only through a sub-view (<c>var f = recon.SubView(..);
        /// f[i] = x;</c>) counted it as read-only, so the dispatcher gathered it into the coalesced copy and every write
        /// was lost (SpawnDev.Codecs Av1EncodeFrameBatchStepKernel, 2026-10-26: batch-of-one != single-frame encode on
        /// WebGPU only). Over-reporting only keeps a parameter out of an optimization; under-reporting loses writes.
        /// </remarks>
        private static List<(global::ILGPU.IR.Values.Parameter Param, int FieldIdx)> ResolveWrittenParameters(Value target)
        {
            var result = new List<(global::ILGPU.IR.Values.Parameter, int)>();
            var work = new Stack<(Value Value, int FieldIdx)>();
            var seen = new HashSet<(Value, int)>();
            work.Push((target, -1));
            while (work.Count > 0)
            {
                var (current, fieldIdx) = work.Pop();
                if (current == null || !seen.Add((current, fieldIdx))) continue;
                switch (current)
                {
                    case global::ILGPU.IR.Values.Parameter p:
                        result.Add((p, fieldIdx));
                        break;
                    case PointerValue pv: // LoadElementAddress, SubViewValue, LoadArrayElementAddress
                        work.Push((pv.Source, fieldIdx));
                        break;
                    case LoadFieldAddress lfa:
                        work.Push((lfa.Source, fieldIdx));
                        break;
                    case GetField gf:
                        // the body-struct field nearest the parameter wins (as ResolveToParameterWithFieldChain)
                        work.Push((gf.ObjectValue, gf.FieldSpan.Index));
                        break;
                    case global::ILGPU.IR.Values.NewView nv:
                        work.Push((nv.Pointer, fieldIdx));
                        break;
                    case CastValue cast: // AddressSpaceCast, PointerCast, ViewCast, ...
                        work.Push((cast.Value, fieldIdx));
                        break;
                    // no Load: a loaded value is data, not an address into the parameter (the helper-argument scan
                    // relies on a loaded scalar NOT resolving)
                    case global::ILGPU.IR.Values.Predicate pred:
                        work.Push((pred.TrueValue, fieldIdx));
                        work.Push((pred.FalseValue, fieldIdx));
                        break;
                    case PhiValue phi:
                        foreach (var source in phi.Nodes)
                            work.Push((source.Resolve(), fieldIdx));
                        break;
                }
            }
            return result;
        }

        /// <summary>
        /// Returns true if the given StructureType is a "body struct" — i.e., it contains
        /// at least one view field (ViewType or struct with View as first field).
        /// Body structs (like ReductionImplementation, InitializerImplementation) cannot be
        /// represented as a single WGSL buffer binding and must be decomposed.
        /// </summary>
        private bool IsBodyStruct(global::ILGPU.IR.Types.StructureType st)
        {
            for (int i = 0; i < st.NumFields; i++)
            {
                var field = st.Fields[i];
                if (IsViewFieldType(field)) return true;
            }
            return false;
        }

        /// <summary>
        /// Returns true if the given type is a view type (ViewType or struct whose first field is a view).
        /// </summary>
        private bool IsViewFieldType(TypeNode type)
        {
            if (type is ViewType) return true;
            if (type is global::ILGPU.IR.Types.StructureType st)
            {
                if (st.NumFields > 0 && (st.Fields[0] is ViewType || st.Fields[0].ToString().Contains("View")))
                    return true;
            }
            if (type.ToString().Contains("View")) return true;
            return false;
        }

        /// <summary>
        /// Whether the sub-word view in field <paramref name="fieldIndex"/> of body-struct parameter
        /// <paramref name="param"/> holds an UNSIGNED element (byte, ushort, QUInt4), read from the kernel's .NET
        /// parameter type. The IR cannot tell: byte and sbyte are both Int8, ushort and short both Int16, QUInt4 and QInt4
        /// both QInt4, so the packed-word load takes the sign from the .NET type. A direct view parameter gets it in
        /// PreScanEmulatedParameters; a view inside a body struct (an ArrayView1D / 2D / 3D parameter, bound as
        /// paramN_f0, or a view field of a user struct) had no sign and was loaded SIGN-extended: a byte 255 was -1 in
        /// the register, so PrecisionConvert.ConvertToSingle&lt;byte&gt; gave f32(bitcast&lt;u32&gt;(-1)) = 4294967295
        /// (5.4.61, Tuvok's UINT8 repro) and a QUInt4 code 15 read back as -1. The view is matched by ordinal: the n-th
        /// view field of the IR struct is the n-th view leaf of the .NET struct (KernelParameterKinds.FlattenUserStruct,
        /// the order the dispatchers bind them in); when the counts differ the sign stays unknown (signed).
        /// </summary>
        private bool IsUnsignedBodyStructSubWordView(global::ILGPU.IR.Values.Parameter param, int fieldIndex, BasicValueType elementType)
        {
            if (elementType != BasicValueType.Int8 && elementType != BasicValueType.Int16 && elementType != BasicValueType.QInt4)
                return false;
            if (param.ParameterType is not global::ILGPU.IR.Types.StructureType st || fieldIndex >= st.NumFields)
                return false;
            int userIdx = param.Index - KernelParamOffset;
            if (userIdx < 0 || userIdx >= EntryPoint.Parameters.Count)
                return false;
            var clrType = EntryPoint.Parameters[userIdx];
            if (clrType.IsByRef) clrType = clrType.GetElementType()!;

            int viewOrdinal = 0, irViews = 0;
            for (int j = 0; j < st.NumFields; j++)
            {
                if (!IsViewFieldType(st.Fields[j])) continue;
                if (j < fieldIndex) viewOrdinal++;
                irViews++;
            }

            Type? viewClrType = null;
            if (typeof(IArrayView).IsAssignableFrom(clrType))
            {
                // ArrayView1D / 2D / 3D<T, TStride>: one view
                if (irViews == 1) viewClrType = clrType;
            }
            else if (SpawnDev.ILGPU.CodeGen.KernelParameterKinds.IsUserStruct(EntryPoint, param.Index))
            {
                var viewLeaves = new List<Type>();
                foreach (var leaf in SpawnDev.ILGPU.CodeGen.KernelParameterKinds.FlattenUserStruct(clrType))
                    if (leaf.IsView) viewLeaves.Add(leaf.Field.FieldType);
                if (viewLeaves.Count == irViews && viewOrdinal < viewLeaves.Count)
                    viewClrType = viewLeaves[viewOrdinal];
            }
            if (viewClrType == null || !viewClrType.IsGenericType)
                return false;
            var element = viewClrType.GetGenericArguments()[0];
            return elementType switch
            {
                BasicValueType.Int8 => element == typeof(byte),
                BasicValueType.Int16 => element == typeof(ushort),
                _ => element == typeof(QUInt4),
            };
        }

        #endregion

        #region Properties

        public EntryPoint EntryPoint { get; }
        public AllocaKindInformation DynamicSharedAllocations { get; }

        /// <summary>
        /// Returns the list of dynamic shared memory override constant info generated during code emission.
        /// </summary>
        public IReadOnlyList<DynamicSharedOverrideInfo> DynamicSharedOverrides => _dynamicSharedOverrides;

        private Value? _indexParameterAddress;

        // Returns 1 if the first IR parameter is an index that should be skipped
        // (for bindings/scalar packing), 0 if it's a user-supplied parameter.
        //
        // For auto-grouped kernels (IndexType = Index1D/2D/3D/LongIndex*),
        // ILGPU always puts the index as Method.Parameters[0] and it should be skipped.
        // Note: Index2D/3D are StructureType in IR (they have X,Y,Z fields).
        //
        // For KernelConfig (stream/explicitly-grouped kernels), the first IR param
        // may or may not be an index. LoadStreamKernel<Index1D, ...> puts Index1D
        // (PrimitiveType) at param 0. LoadStreamKernel<ArrayView<T>> puts a ViewType.
        // We only skip primitives (actual index types), not views or structs.
        private int KernelParamOffset
        {
            get
            {
                if (EntryPoint.IndexType == IndexType.None) return 0;

                // For auto-grouped kernels, the first param is always the index — skip it.
                // This covers Index1D (PrimitiveType), Index2D/3D (StructureType), and LongIndex* types.
                if (EntryPoint.IndexType != IndexType.KernelConfig) return 1;

                // KernelConfig: explicitly grouped / grid-stride kernels.
                // ILGPU's KernelIndexParameterOffset is 0 for KernelConfig, meaning ALL
                // params are in EntryPoint.Parameters[]. However, stream kernels loaded
                // via LoadStreamKernel<Index1D, ...> have Index1D as Parameters[0] —
                // this is the thread index and should be skipped (mapped to global_id.x).
                //
                // Grid-stride kernels (e.g. reduce, initialize) use LongIndex1D as their
                // first param — this is the padded data count, NOT a thread index.
                // It must NOT be skipped; it needs a buffer binding.
                //
                // Distinction: Index1D/2D/3D → stream kernel index → skip (offset=1)
                //              LongIndex1D/2D/3D → grid-stride data count → don't skip (offset=0)
                //
                // This mirrors the runtime's runtimeIndexSkip logic in WebGPUAccelerator.cs.
                if (EntryPoint.Parameters.Count > 0)
                {
                    var firstParamType = EntryPoint.Parameters[0];
                    if (firstParamType == typeof(Index1D) || firstParamType == typeof(Index2D) || firstParamType == typeof(Index3D))
                        return 1;
                }
                return 0;
            }
        }


        #endregion

        #region Methods

        /// <summary>
        /// Returns true if the atomic target pointer resolves to a parameter that was
        /// detected as float-typed during ScanForAtomicUsage. Used by the base class
        /// GenerateCode(GenericAtomic) to select the CAS-loop emulation path.
        /// </summary>
        protected override bool IsFloatAtomicTarget(global::ILGPU.IR.Value target)
        {
            // Check direct parameter float atomics
            if (ResolveToParameter(target, throughSubViews: true) is global::ILGPU.IR.Values.Parameter param
                && _floatAtomicParameters.Contains(param.Index))
                return true;

            // Check body struct float atomic fields (e.g. ReductionImplementation.Output view)
            if (ResolveToParameterWithFieldChain(target, out var bsParam, out var fieldIdx)
                && fieldIdx >= 0
                && _bodyStructAtomicFloatFields.Contains((bsParam!.Index, fieldIdx)))
                return true;

            return false;
        }

        /// <summary>
        /// Returns true if the atomic target pointer resolves to a parameter that was
        /// detected as unsigned during ScanForAtomicUsage. Used by the base class
        /// GenerateCode(GenericAtomic) to use atomic&lt;u32&gt; operations for unsigned semantics.
        /// </summary>
        /// <summary>
        /// The buffer behind <paramref name="ptr"/> is <c>array&lt;atomic&lt;u32&gt;&gt;</c> while its values are i32 or f32 in
        /// the kernel: an unsigned buffer (uint locals are i32 here) or a float one (atomic f32 = a CAS loop on the bits).
        /// A plain load / store of such a buffer (one the kernel ALSO updates with Atomic.*) must bitcast, as the atomic
        /// ops do: `atomicStore(p, 0)` of a uint buffer was `atomicStore(ptr&lt;..atomic&lt;u32&gt;&gt;, i32)`, which Tint
        /// rejects (SpawnDev.Codecs zlib EmitLanesKernel, 2026-10-27), and a float one stored / loaded f32 the same way.
        /// </summary>
        private bool AtomicHoldsU32(global::ILGPU.IR.Value ptr) => IsUnsignedAtomicTarget(ptr) || IsFloatAtomicTarget(ptr);

        private string AtomicStoreValue(global::ILGPU.IR.Value ptr, Variable val) =>
            AtomicHoldsU32(ptr) ? BitcastToU32(val.ToString(), val.Type) : val.ToString();

        protected override bool IsUnsignedAtomicTarget(global::ILGPU.IR.Value target)
        {
            // Check direct parameter unsigned atomics
            if (ResolveToParameter(target, throughSubViews: true) is global::ILGPU.IR.Values.Parameter param
                && _unsignedAtomicParameters.Contains(param.Index))
                return true;

            // Check body struct unsigned atomic fields
            if (ResolveToParameterWithFieldChain(target, out var bsParam, out var fieldIdx)
                && fieldIdx >= 0
                && _bodyStructUnsignedAtomicFields.Contains((bsParam!.Index, fieldIdx)))
                return true;

            return false;
        }

        /// <summary>
        /// Returns true if the atomic target pointer resolves to a parameter with an emulated
        /// 64-bit element type (emu_i64, emu_u64, emu_f64). WGSL doesn't support atomic
        /// operations on vec2&lt;u32&gt;, so these must use plain storage and a direct store.
        /// </summary>
        protected override bool IsEmulated64BitAtomicTarget(global::ILGPU.IR.Value target)
        {
            // Check direct parameter emulated 64-bit atomics
            if (ResolveToParameter(target, throughSubViews: true) is global::ILGPU.IR.Values.Parameter param
                && (_emulatedI64Params.Contains(param.Index) || _emulatedF64Params.Contains(param.Index))
                && _atomicParameters.Contains(param.Index))
                return true;

            // Check body struct emulated 64-bit atomic fields
            if (ResolveToParameterWithFieldChain(target, out var bsParam, out var fieldIdx)
                && fieldIdx >= 0
                && _bodyStructEmulated64AtomicFields.Contains((bsParam!.Index, fieldIdx)))
                return true;

            return false;
        }

        private TypeNode UnwrapType(TypeNode type)
        {
            var current = type;
            while (current != null)
            {
                if (current is global::ILGPU.IR.Types.PointerType ptr)
                {
                    current = ptr.ElementType;
                    continue;
                }
                return current;
            }
            return type;
        }

        private bool IsViewStructure(TypeNode type)
        {
            if (type is ViewType) return true;
            if (type is StructureType st)
            {
                if (st.ToString().Contains("View")) return true;
                if (st.NumFields >= 2 && st.Fields[0] is PointerType) return true;
            }
            return false;
        }

        public override void GenerateHeader(StringBuilder builder)
        {
            // ── Shader header comment ──
            // Emitted at the top of every generated shader for debugging. Use the SOURCE method name
            // (stable), NOT the IR Method.Name - the latter carries the IRContext's per-context
            // ordinal (e.g. "_41" live vs "_2" offline) which makes a precompiled artifact's bytes
            // depend on compile-order history and breaks offline==runtime determinism (Seven, 2026-06-11).
            builder.AppendLine($"// Kernel: {EntryPoint.MethodInfo?.Name ?? Method.Name}");
            builder.AppendLine($"// WorkgroupSize: {GetWorkgroupSize()}");
            if (_generatorArgs.SharedMemoryResolver.Count > 0)
            {
                builder.AppendLine($"// SharedMemory: {string.Join(", ", _generatorArgs.SharedMemoryResolver.GetVariableNames())}");
            }
            if (TypeGenerator.KernelUsesI64 == true || TypeGenerator.KernelUsesF64 == true)
            {
                var emuParts = new List<string>();
                if (TypeGenerator.KernelUsesI64 == true) emuParts.Add("i64");
                if (TypeGenerator.KernelUsesF64 == true) emuParts.Add("f64");
                builder.AppendLine($"// Emulation: {string.Join(", ", emuParts)}");
            }
            builder.AppendLine();

            // Pre-scan for Broadcast and subgroup usage
            ScanForSubgroupAndBroadcastUsage();

            // Emit WGSL enable directives at the very top of the module
            // These must appear before any other declarations
            // For subgroups: ALWAYS emit a placeholder when the backend supports subgroups.
            // The IR pre-scan may miss subgroup usage that gets injected during body generation
            // (e.g., algorithm helper functions like reduce that emit subgroupAdd).
            // The placeholder is resolved AFTER full body generation by WebGPUBackend.Compile(),
            // which checks if the final WGSL actually contains subgroup builtins.
            if (Backend.HasSubgroups)
                builder.AppendLine("/*__WGSL_ENABLE_SUBGROUPS_PLACEHOLDER__*/");
            // f16 likewise (5.4.80): a kernel that uses neither must give the SAME text on every device, or the precompiler finds it
            // dependent on f16 / subgroups and ships a copy for each (and none for a Mac). The blank line is for all of them.
            if (Backend.HasShaderF16)
                builder.AppendLine("/*__WGSL_ENABLE_F16_PLACEHOLDER__*/");
            builder.AppendLine();

            // Use the emulation flags already set by SetEmulationFlags() in GenerateCode().
            // GenerateCode() runs BEFORE GenerateHeader() (CodeGeneratorBackend.Compile order),
            // and it scans both the kernel's IR AND helper methods' IR for Int64/Float64.
            // This ensures the emulation library inclusion matches the body's emulation usage.
            bool needsI64Emulation = TypeGenerator.KernelUsesI64 == true;
            bool needsF64Emulation = TypeGenerator.KernelUsesF64 == true;
            // Float16 emulation is needed whenever any parameter was registered as a
            // sub-word Float16 param (populated only when !Backend.HasShaderF16). Load/store
            // call-sites emit `_f16_to_f32` / `_f32_to_f16` from WGSLEmulationLibrary.F16Functions.
            // The FloatAsIntCast / IntAsFloatCast paths also emit these helpers when the IR
            // type is Float16 but the WGSL type is "f32" (emulated path), which happens in
            // kernels that handle RadixSortPair<Half, int> - the Half lives in a struct field,
            // not a direct parameter, so _subWordFloat16Params stays empty. Track that case
            // via _kernelReferencesF16Helpers set at emit time.
            // Packed-float emulation used INSIDE a NoInlining helper: scan helper params HERE (in
            // GenerateHeader, AFTER body codegen, so NonInlineMethods are populated - they are empty at
            // SetEmulationFlags time) for FP4/FP8/bf16 view params and flip the matching flag. A helper that
            // only LOADS such a view never trips the FloatAsInt/IntAsFloat emit path that otherwise sets
            // these, and the KERNEL's _subWord*Params is empty (it just passes the view through) - so the
            // conversion fn (_e2m1_to_f32 / _e4m3_to_f32 / _bf16_to_f32 ...) would be called but never
            // emitted ("unresolved call target"). QInt4/QUInt4 decode to int with no conversion fn.
            // Scan the KERNEL's own params (a kernel that passes its FP4/FP8/bf16 view to a helper has that
            // view as a parameter, even when it never loads it itself so _subWord*Params stays empty) AND
            // any enumerable helper methods' params.
            foreach (var hm in EnumerateAllHelperMethods().Prepend(Method))
                foreach (var hp in hm.Parameters)
                    if (hp.ParameterType is ViewType hvt && hvt.ElementType is PrimitiveType hept)
                        switch (hept.BasicValueType)
                        {
                            case BasicValueType.Float4E2M1: _kernelReferencesFP4Helpers = true; break;
                            case BasicValueType.Float8E4M3:
                            case BasicValueType.Float8E5M2: _kernelReferencesFP8Helpers = true; break;
                            case BasicValueType.BFloat16: _kernelReferencesBF16Helpers = true; break;
                        }
            // A conversion into bf16 / FP8 / FP4 calls the encode + decode helpers too (BuildConvertExpression), and so
            // does the per-result rounding of arithmetic in those types (and in emulated Half): RoundLowPrecisionResult
            foreach (var hm in EnumerateAllHelperMethods().Prepend(Method))
                foreach (var hb in hm.Blocks)
                    foreach (var hv in hb)
                        if ((hv.Value is ConvertValue hcv && hcv.Value.BasicValueType != hcv.BasicValueType)
                            || (hv.Value is ArithmeticValue or MethodCall && LowPrecisionRoundTrip(hv.Value.BasicValueType) is not null))
                            switch (hv.Value.BasicValueType)
                            {
                                case BasicValueType.Float16 when !Backend.HasShaderF16: _kernelReferencesF16Helpers = true; break;
                                case BasicValueType.Float4E2M1: _kernelReferencesFP4Helpers = true; break;
                                case BasicValueType.Float8E4M3:
                                case BasicValueType.Float8E5M2: _kernelReferencesFP8Helpers = true; break;
                                case BasicValueType.BFloat16: _kernelReferencesBF16Helpers = true; break;
                            }

            bool needsF16Emulation = _subWordFloat16Params.Count > 0 || _kernelReferencesF16Helpers;
            bool needsBF16Emulation = _subWordBFloat16Params.Count > 0 || _kernelReferencesBF16Helpers;
            bool needsFP8Emulation = _subWordFloat8Params.Count > 0 || _kernelReferencesFP8Helpers;
            bool needsFP4Emulation = _subWordFloat4Params.Count > 0 || _kernelReferencesFP4Helpers;

            // Emit minimal emulation library: only functions actually used by the kernel body
            if (needsF64Emulation || needsI64Emulation || needsF16Emulation || needsBF16Emulation || needsFP8Emulation || needsFP4Emulation)
            {
                // The minimal-trim greps THIS body string for each emulation fn name. Helper (NoInlining)
                // fns are generated in PARALLEL by a separate WGSLFunctionGenerator, so their bodies are NOT
                // in Builder - a packed-float conversion used ONLY inside a helper (e.g. _e2m1_to_f32) would
                // be trimmed out -> "unresolved call target". When a _kernelReferences*Helpers flag is set
                // (a helper has an FP4/FP8/bf16 view param), append the conversion fn names so they survive
                // the trim. (Idempotent for the radix path, which already has them in the kernel body.)
                // AppendUsedFunctions matches `name + "("`, so the forced refs MUST include the open paren.
                string emulScanBody = Builder.ToString();
                if (_kernelReferencesF16Helpers) emulScanBody += "\n_f16_to_f32( _f32_to_f16(\n";
                if (_kernelReferencesBF16Helpers) emulScanBody += "\n_bf16_to_f32( _f32_to_bf16(\n";
                if (_kernelReferencesFP8Helpers) emulScanBody += "\n_e4m3_to_f32( _e5m2_to_f32( _f32_to_e4m3( _f32_to_e5m2(\n";
                if (_kernelReferencesFP4Helpers) emulScanBody += "\n_e2m1_to_f32( _f32_to_e2m1(\n";

                builder.AppendLine("// ============ Emulation Library ============");
                builder.AppendLine(WGSLEmulationLibrary.GetMinimalEmulationLibrary(
                    needsF64Emulation,
                    Backend.F64Mode,
                    needsI64Emulation,
                    needsF16Emulation,
                    emulScanBody,
                    includeBF16: needsBF16Emulation,
                    includeFP8: needsFP8Emulation,
                    includeFP4: needsFP4Emulation,
                    guardF64ErrorTerms: Backend.GuardF64ErrorTerms));
            }

            // F32 Inf/NaN literal helpers - always available because:
            //   1. They're tiny (3 functions, ~6 lines).
            //   2. Trimming them based on kernel body grep is fragile because
            //      the codegen may emit them from FormatFloat in places we
            //      can't easily detect (constants used as default values,
            //      identity-property emission, etc.).
            //   3. They MUST be functions (not const-bitcast literals)
            //      because WGSL's const-evaluator rejects expressions that
            //      yield non-finite values - `bitcast<f32>(0x7F800000u)`
            //      would const-eval to +Inf and trip "Invalid ComputePipeline".
            //   4. Function calls aren't const-evaluated, so the bitcast
            //      runs at runtime where producing +Inf / -Inf / NaN is
            //      explicitly permitted.
            builder.AppendLine("// ============ F32 Special Value Helpers ============");
            builder.AppendLine(WGSLEmulationLibrary.F32SpecialValueFunctions);
            // Correctly rounded f32 division / sqrt (the emitters call them unless MathMode.Fast): a placeholder that
            // WebGPUBackend.Compile replaces with the functions only when the finished module (helpers included, which
            // are generated after this header) calls one; every shader carrying them grew SpawnDev.Codecs' VP9 shaders
            // by 4,034 chars each, all dead code (Geordi, 2026-11-14).
            builder.AppendLine(WGSLEmulationLibrary.F32CorrectlyRoundedPlaceholder);

            // Emit hoisted i64 constants (deduplicated across kernel + helper bodies)
            if (_baseArgs.I64Constants.Count > 0)
            {
                builder.AppendLine("// ============ Hoisted i64 Constants ============");
                foreach (var (pair, name) in _baseArgs.I64Constants)
                    builder.AppendLine(
                        $"const {name} : vec2<u32> = vec2<u32>({pair.Lo}u, {pair.Hi}u);");
                builder.AppendLine();
            }

            // Auto-grouped kernels: WebGPU dispatches ceil(userDim/workgroupSize) workgroups, which often
            // exceeds the data size, so a range check stops the excess threads (WGSL's clamped indexing would
            // otherwise make them overwrite the last valid element). The user dimension is read from
            // _scalar_params[0] at the top of main (SetupIndexVariables) - NOT a pipeline `override`, which
            // compiled a new pipeline for every distinct dispatch size (ScalarPackingEntry.IsUserDim).

            // Emit struct definitions (may reference emu_i64/emu_f64 from the library above)
            TypeGenerator.GenerateTypeDefinitions(builder);

            int bindingIdx = 0;
            int paramOffset = KernelParamOffset;

            // --- SCALAR PACKING ---
            // Instead of emitting one @binding per param, we pack all non-view, non-struct
            // scalar params into a single array<u32> storage buffer. This drastically reduces
            // the binding count, staying within WebGPU's maxStorageBuffersPerShaderStage limit.
            //
            // Phase 1: Classify params and emit view bindings. Collect scalar packing info.
            // Phase 2: Emit single packed scalar binding (if any).

            var scalarManifest = new List<ScalarPackingEntry>();
            int scalarSlotOffset = FirstScalarSlot; // current u32 slot index in packed buffer
            for (int axis = 0; axis < UserDimSlotCount; axis++)
                scalarManifest.Add(new ScalarPackingEntry
                {
                    ParamIndex = -2, ByteOffset = axis * 4, ByteSize = 4, WgslType = "u32", IsUserDim = true,
                    UserDimAxis = axis,
                });
            for (int axis = 0; axis < ExplicitIndexSlotCount; axis++)
                scalarManifest.Add(new ScalarPackingEntry
                {
                    ParamIndex = -4, ByteOffset = (UserDimSlotCount + axis) * 4, ByteSize = 4, WgslType = "i32",
                    IsExplicitIndex = true, UserDimAxis = axis,
                });
            // Track view (buffer) params and their binding indices for view offset entries
            var viewParamBindingIndices = new List<(int paramIndex, int bindingIndex)>();

            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                var elementType = GetBufferElementType(param.ParameterType);
                var wgslType = TypeGenerator[elementType];

                // Debug info
                builder.AppendLine($"// Param {param.Index}: {param.ParameterType} (Element: {elementType})");

                // --- BODY STRUCT DECOMPOSITION ---
                // We must check for body structs (e.g. ReductionImplementation<T>, InitializerImplementation<T>)
                // that contain view fields mixed with scalar fields.
                // These get decomposed into individual bindings.
                //
                // Challenge: ArrayView2D/3D are also StructureTypes with a view field, but they
                // should NOT be treated as body structs. They are handled by the IsMultiDim / view
                // binding path, which matches the runtime's binding layout.
                //
                // Solution: For grid-stride kernels (KernelParamOffset == 0), ALL struct params with
                // view fields are body structs — grid-stride kernels never receive raw view params.
                // For stream kernels (KernelParamOffset > 0), use IsMultiDim to exclude view wrappers.
                IsMultiDim(param, out var earlyIsMultiDim, out var earlyIsView, out var earlyIs1D, out var earlyIs2D, out var earlyIs3D);
                if (param.ParameterType is global::ILGPU.IR.Types.StructureType earlyBodyStructType
                    && IsBodyStruct(earlyBodyStructType)
                    && (KernelParamOffset == 0 || !earlyIsMultiDim))
                {
                    var fieldInfos = new List<BodyStructFieldInfo>();
                    string lastViewBindingName = "";
                    int viewMetadataPhase = 0; // 0=idle, 1=after view ptr (expect Int64), 2=after Int64 (expect optional Int8)

                    for (int fi = 0; fi < earlyBodyStructType.NumFields; fi++)
                    {
                        var fieldType = earlyBodyStructType.Fields[fi];
                        bool fieldIsView = IsViewFieldType(fieldType);
                        if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-Field] param.Index={param.Index} fi={fi} type={fieldType} IsView={fieldIsView} phase={viewMetadataPhase} lastViewName='{lastViewBindingName}'");
                        // Capture lastViewBindingName BEFORE any potential reset in the state machine below,
                        // so AssociatedViewBindingName is correctly set for metadata fields.
                        string capturedViewBindingName = lastViewBindingName;

                        // Detect view metadata: Int64 or Int8 fields immediately following a view field
                        // These are internal fields of ArrayView1D (Length, flag) — not user scalars
                        //
                        // ArrayView1D<T, Dense> IR structure: [ptr(ViewType), Int64(length), Int8(valid_flag)]
                        // ArrayView<T>          IR structure: [ptr(ViewType), Int64(length)] (no flag)
                        //
                        // We use a state machine (viewMetadataPhase) to track position in this sequence:
                        //   0 = no view being tracked (reset state)
                        //   1 = saw a view ptr; expecting Int64 length next
                        //   2 = saw the Int64 length; expecting optional Int8 flag next
                        // Any field outside expected sequence → reset to 0.
                        //
                        // CRITICAL: This prevents ReducedValue:long (Int64) from being misclassified
                        // as a second view's length metadata when it immediately follows a view's
                        // Int64 length field (which occurs in ArrayView<T> with no Int8 flag).
                        bool isViewMetadata = false;
                        bool isLengthField = false;
                        if (fieldIsView)
                        {
                            // View pointer encountered — next field should be Int64 length
                            viewMetadataPhase = 1;
                        }
                        else if (viewMetadataPhase == 1)
                        {
                            string typeStr = fieldType.ToString();
                            // Only mark as view-length metadata if:
                            // 1. The type is Int64 (view lengths are always Int64), AND
                            // 2. This is NOT the last field in the struct.
                            // Reason: ILGPU's DCE can remove the Output view's Length field when it's
                            // never accessed. When DCE removes Output.Length, ReducedValue (e.g., long/ulong)
                            // becomes the field immediately after the Output view ptr — and it's also Int64!
                            // If there's no next field, this must be ReducedValue, not a view length.
                            bool isLastField = (fi == earlyBodyStructType.NumFields - 1);
                            if (typeStr.Contains("Int64") && !isLastField)
                            {
                                isViewMetadata = true;
                                isLengthField = true;
                                viewMetadataPhase = 2; // Now expecting optional Int8 flag
                            }
                            else
                            {
                                // Unexpected type where length should be, OR last field — reset
                                viewMetadataPhase = 0;
                                lastViewBindingName = "";
                            }
                        }
                        else if (viewMetadataPhase == 2)
                        {
                            // Just after Int64 length: expecting optional Int8 flag
                            string typeStr = fieldType.ToString();
                            if (typeStr.Contains("Int8"))
                            {
                                isViewMetadata = true;
                                isLengthField = false;
                                viewMetadataPhase = 0; // Int8 is the last metadata field — reset
                                lastViewBindingName = "";
                            }
                            else
                            {
                                // No Int8 flag (e.g., ArrayView<T> vs ArrayView1D) — this is a user scalar
                                // Reset phase and treat this field normally (user scalar)
                                viewMetadataPhase = 0;
                                lastViewBindingName = "";
                            }
                        }
                        else
                        {
                            // Not in metadata tracking (viewMetadataPhase == 0) — user scalar or another view
                            // lastViewBindingName is already "" here; no action needed
                        }

                        var info = new BodyStructFieldInfo
                        {
                            FieldIndex = fi,
                            FieldType = fieldType,
                            IsView = fieldIsView,
                            IsScalar = !fieldIsView,
                            IsViewMetadata = isViewMetadata,
                            IsLengthField = isLengthField,
                            AssociatedViewBindingName = isViewMetadata ? capturedViewBindingName : "",
                        };
                        fieldInfos.Add(info);

                        if (fieldIsView)
                        {
                            // View field: create a separate buffer binding (or share a coalesced one).
                            // If DecideCoalesceGroups marked this field as a coalesce member, use the
                            // group's shared binding name. Only the LEADER emits a @binding decl;
                            // non-leaders skip emission and reuse the leader's binding index.
                            bool isCoalesceMember = _coalesceMembership.TryGetValue((param.Index, fi), out var coalesceGroup);
                            bool isCoalesceLeader = isCoalesceMember && _coalesceLeaders.Contains((param.Index, fi));
                            string bindingName = isCoalesceMember ? coalesceGroup!.BindingName : $"param{param.Index}_f{fi}";
                            info.BindingName = bindingName;
                            lastViewBindingName = bindingName;

                            // Determine element type for this view field
                            var viewElemType = GetBufferElementType(fieldType);
                            var viewWgslType = TypeGenerator[viewElemType];

                            // Check if this view field is atomic
                            bool fieldIsAtomic = _bodyStructAtomicFields.Contains((param.Index, fi));
                            bool fieldIsFloatAtomic = _bodyStructAtomicFloatFields.Contains((param.Index, fi));
                            bool fieldIsUnsignedAtomic = _bodyStructUnsignedAtomicFields.Contains((param.Index, fi));

                            string bindingWgslType = viewWgslType;
                            bool is64Emu = (Backend.EnableF64Emulation && viewWgslType == "emu_f64") ||
                                           (Backend.EnableI64Emulation && (viewWgslType == "emu_i64" || viewWgslType == "emu_u64"));

                            // Track sub-word view fields inside body structs
                            bool isSubWordField = false;
                            if (viewElemType is PrimitiveType bsPt)
                            {
                                int bsElemSize = 0;
                                if (bsPt.BasicValueType == BasicValueType.Int8)
                                    bsElemSize = 1;
                                else if (bsPt.BasicValueType == BasicValueType.Int16)
                                    bsElemSize = 2;
                                else if (bsPt.BasicValueType == BasicValueType.Float16 && !Backend.HasShaderF16)
                                    bsElemSize = 2;
                                else if (bsPt.BasicValueType == BasicValueType.BFloat16)
                                    bsElemSize = 2; // bf16 is always emulated (2-byte packed)
                                else if (bsPt.BasicValueType == BasicValueType.Float8E4M3
                                    || bsPt.BasicValueType == BasicValueType.Float8E5M2)
                                    bsElemSize = 1; // FP8 always emulated (1-byte packed, 4 per atomic<u32>)
                                else if (bsPt.BasicValueType == BasicValueType.Float4E2M1)
                                    bsElemSize = 1; // FP4 always emulated (1-byte packed, 4 per atomic<u32>, nibble)
                                else if (bsPt.BasicValueType == BasicValueType.QInt4)
                                    // Packed signed 4-bit (TRUE 2-nibbles-per-byte, 8 per atomic<u32>).
                                    // elemSize=1 only marks it sub-word here; the _subWordQInt4Params tag
                                    // below routes Load/Store to the 8-per-word NIBBLE path (word=idx>>3),
                                    // NOT the 4-per-word byte path. Without this case a body-struct QInt4
                                    // view field (the radix sort's param0_f0/param1_f0 keys, since
                                    // ArrayView1D<QInt4> is itself a body struct) stayed elemSize=0 ->
                                    // bound array<i32> with plain element load/store instead of the packed
                                    // atomic<u32> nibble RMW. That is the WebGPU-only QInt4 radix mis-sort:
                                    // the shader indexed the 8/word-packed buffer as one i32 per element.
                                    bsElemSize = 1;
                                if (bsElemSize > 0)
                                {
                                    // Use syntheticViewParamIdx as key since body struct fields
                                    // don't have their own param.Index
                                    int synthIdx = (param.Index + 1) * 1000 + fi;
                                    _subWordParams[synthIdx] = bsElemSize;
                                    // byte / ushort / QUInt4: the packed load zero-extends (see IsUnsignedBodyStructSubWordView)
                                    if (IsUnsignedBodyStructSubWordView(param, fi, bsPt.BasicValueType))
                                        _subWordUnsignedParams.Add(synthIdx);
                                    if (bsPt.BasicValueType == BasicValueType.Float16 && !Backend.HasShaderF16)
                                        _subWordFloat16Params.Add(synthIdx);
                                    else if (bsPt.BasicValueType == BasicValueType.BFloat16)
                                        // bf16 body-struct view field: classify as sub-word so the
                                        // buffer is declared array<atomic<u32>> (packed), matching the
                                        // packed atomicLoad the bf16 load path emits. Without this the
                                        // declaration was array<f32> -> atomicLoad-on-f32 WGSL error.
                                        _subWordBFloat16Params.Add(synthIdx);
                                    else if (bsPt.BasicValueType == BasicValueType.Float8E4M3)
                                        // FP8 body-struct view field: same reason as bf16 - declare
                                        // array<atomic<u32>> (4 per word) so the packed atomicLoad +
                                        // _e4m3_to_f32 the FP8 load path emits has a matching binding
                                        // (was array<f32> -> atomicLoad-on-f32 mismatch, the radix
                                        // sort key buffer corruption on WebGPU).
                                        _subWordFloat8Params[synthIdx] = true;
                                    else if (bsPt.BasicValueType == BasicValueType.Float8E5M2)
                                        _subWordFloat8Params[synthIdx] = false;
                                    else if (bsPt.BasicValueType == BasicValueType.Float4E2M1)
                                        // FP4 body-struct view field: same reason as FP8 - declare
                                        // array<atomic<u32>> (4 per word) so the packed atomicLoad +
                                        // _e2m1_to_f32 the FP4 load path emits has a matching binding.
                                        _subWordFloat4Params.Add(synthIdx);
                                    else if (bsPt.BasicValueType == BasicValueType.QInt4)
                                        // QInt4 body-struct view field: declare array<atomic<u32>> so the
                                        // 8-per-word nibble atomicLoad/atomicAnd+atomicOr RMW the QInt4
                                        // Load/Store path emits has a matching binding (was array<i32> ->
                                        // plain element load/store, the WebGPU QInt4 radix mis-sort).
                                        _subWordQInt4Params.Add(synthIdx);
                                    isSubWordField = true;
                                }
                            }

                            if (is64Emu)
                            {
                                bindingWgslType = "u32";
                            }
                            else if (_packedStructBSFieldLayouts.TryGetValue((param.Index, fi), out var declBsPsLayout))
                            {
                                // Packed struct view field: bind as array<u32> using CPU layout packing
                                // (atomic when elements share words)
                                bindingWgslType = declBsPsLayout[0].ByteAddressed ? "atomic<u32>" : "u32";
                            }
                            else if (isSubWordField)
                            {
                                // Sub-word view field: atomic<u32> for thread-safe RMW
                                bindingWgslType = "atomic<u32>";
                            }

                            if (fieldIsAtomic)
                            {
                                if (is64Emu)
                                {
                                    // Emulated 64-bit atomic body-struct field: stored as two u32
                                    // words per element. The per-word atomic ops (atomicLoad,
                                    // atomicStore, atomicCompareExchangeWeak, atomicAdd-on-hi)
                                    // used by the Min/Max/Exchange spinlock and Add CAS loop
                                    // require the binding type to be atomic<u32>.
                                    bindingWgslType = "atomic<u32>";
                                    _bodyStructEmulated64AtomicFields.Add((param.Index, fi));
                                }
                                else if (fieldIsFloatAtomic || fieldIsUnsignedAtomic)
                                    bindingWgslType = "atomic<u32>";
                                else
                                    bindingWgslType = $"atomic<{viewWgslType}>";
                            }

                            // Coalesced binding emission:
                            //   LEADER (or non-coalesced):   emit @binding decl + advance bindingIdx
                            //   NON-LEADER coalesce member:  share leader's bindingIdx — DO NOT emit decl + DO NOT advance
                            // The viewParamBindingIndices entry is recorded for EVERY field (leader and non-leader)
                            // because each field still needs its own per-field offset slot in _scalar_params.
                            // Non-leader members map their synthetic param index to the LEADER's binding index.
                            int syntheticViewParamIdx = (param.Index + 1) * 1000 + fi;
                            int recordedBindingIdx;
                            if (isCoalesceMember && !isCoalesceLeader)
                            {
                                // Map to the leader's binding index; the group's BindingIndex was set when
                                // the leader was emitted (always processed first because we walk fields in IR order).
                                builder.AppendLine($"// Body struct field {fi}: {fieldType} (view, coalesced into {bindingName})");
                                recordedBindingIdx = coalesceGroup!.BindingIndex;
                            }
                            else
                            {
                                if (isCoalesceLeader)
                                {
                                    builder.AppendLine($"// Body struct field {fi}: {fieldType} (view, COALESCE LEADER for {bindingName})");
                                    // Coalesce binding type override: use the group's chosen WGSL type so
                                    // mixed sources (e.g. emu_i64 stored as u32) keep a single declaration.
                                    bindingWgslType = coalesceGroup!.BindingWgslType;
                                    coalesceGroup.BindingIndex = bindingIdx;
                                }
                                else
                                {
                                    builder.AppendLine($"// Body struct field {fi}: {fieldType} (view)");
                                }
                                builder.AppendLine($"@group(0) @binding({bindingIdx}) var<storage, read_write> {bindingName} : array<{bindingWgslType}>;");
                                if (!isCoalesceLeader) _bindingElementWords[bindingIdx] = WordsPerIndexedElement(GetBufferElementType(fieldType), bindingWgslType);
                                recordedBindingIdx = bindingIdx;
                                bindingIdx++;
                            }
                            viewParamBindingIndices.Add((syntheticViewParamIdx, recordedBindingIdx));
                        }
                        else if (isViewMetadata)
                        {
                            // View metadata field: NOT packed into _scalar_params
                            // Will use arrayLength(&bindingName) or 0 in SetupParameterBindings
                            builder.AppendLine($"// Body struct field {fi}: {fieldType} (view metadata, {(isLengthField ? "length" : "flag")})");
                            // Don't reset lastViewBindingName — there may be more metadata fields
                        }
                        else
                        {
                            // User scalar field: pack into _scalar_params
                            lastViewBindingName = ""; // Reset view tracking
                            var scalarElemType = GetBufferElementType(fieldType);
                            var scalarWgslType = TypeGenerator[scalarElemType];

                            bool isEmuF64 = Backend.EnableF64Emulation && scalarWgslType == "emu_f64";
                            bool isEmuI64 = Backend.EnableI64Emulation && (scalarWgslType == "emu_i64" || scalarWgslType == "emu_u64");
                            int slotCount = (isEmuF64 || isEmuI64) ? 2 : 1;

                            info.ScalarSlot = scalarSlotOffset;

                            // Use a synthetic param index for the scalar manifest entry
                            // We encode it as (paramIndex + 1) * 1000 + fieldIndex to make it unique
                            // IMPORTANT: use (param.Index + 1) so that grid-stride kernels with
                            // param.Index == 0 still produce a synthetic >= 1000, which is how the
                            // runtime decoder distinguishes body-struct scalars from real params.
                            int syntheticParamIdx = (param.Index + 1) * 1000 + fi;
                            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-BodyStruct] param.Index={param.Index}, fi={fi}, syntheticParamIdx={syntheticParamIdx}, paramOffset={paramOffset}, wgslType={scalarWgslType}");
                            var entry = new ScalarPackingEntry
                            {
                                ParamIndex = syntheticParamIdx,
                                ByteOffset = scalarSlotOffset * 4,
                                ByteSize = slotCount * 4,
                                WgslType = scalarWgslType,
                                IsEmulatedF64 = isEmuF64,
                                IsEmulatedI64 = isEmuI64,
                                IsStruct = false,
                            };
                            scalarManifest.Add(entry);
                            builder.AppendLine($"// Body struct field {fi}: {fieldType} (user scalar, slot {scalarSlotOffset})");
                            scalarSlotOffset += slotCount;
                        }
                    }
                    _bodyStructParams[param.Index] = fieldInfos;
                    continue; // Skip normal binding logic for this param
                }

                // Determine if this is a view, multidim view, struct, or primitive scalar
                IsMultiDim(param, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);

                bool isStruct = param.ParameterType is global::ILGPU.IR.Types.StructureType && !isView;
                bool isAtomic = _atomicParameters.Contains(param.Index);

                // Check emulation
                bool isEmulatedF64 = Backend.EnableF64Emulation && wgslType == "emu_f64";
                bool isEmulatedI64 = Backend.EnableI64Emulation && (wgslType == "emu_i64" || wgslType == "emu_u64");

                // If parameter is a view, check its element type for emulation tracking
                if (isView)
                {
                    var paramElemType = GetBufferElementType(param.ParameterType);
                    string elemWgslType = TypeGenerator[paramElemType];
                    if (Backend.EnableF64Emulation && elemWgslType == "emu_f64")
                        isEmulatedF64 = true;
                    if (Backend.EnableI64Emulation && (elemWgslType == "emu_i64" || elemWgslType == "emu_u64"))
                        isEmulatedI64 = true;
                    // Track sub-word element views: WGSL has no 8/16-bit types,
                    // buffer is array<u32>, element access needs sub-word extraction
                    if (paramElemType is PrimitiveType pt)
                    {
                        // BasicValueType: Int8 covers both sbyte/byte, Int16 covers both short/ushort
                        // (ILGPU IR doesn't distinguish signed/unsigned at storage level)
                        switch (pt.BasicValueType)
                        {
                            case BasicValueType.Int8:
                                _subWordParams[param.Index] = 1; // 1 byte per element
                                break;
                            case BasicValueType.Int16:
                                _subWordParams[param.Index] = 2; // 2 bytes per element
                                break;
                            case BasicValueType.Float16:
                                if (!Backend.HasShaderF16)
                                {
                                    _subWordParams[param.Index] = 2; // emulated f16 = 2 bytes
                                    _subWordFloat16Params.Add(param.Index);
                                }
                                break;
                            case BasicValueType.BFloat16:
                                _subWordParams[param.Index] = 2; // bfloat16 always emulated = 2 bytes
                                _subWordBFloat16Params.Add(param.Index);
                                break;
                            case BasicValueType.Float8E4M3:
                                _subWordParams[param.Index] = 1; // FP8 always emulated = 1 byte
                                _subWordFloat8Params[param.Index] = true;
                                break;
                            case BasicValueType.Float8E5M2:
                                _subWordParams[param.Index] = 1;
                                _subWordFloat8Params[param.Index] = false;
                                break;
                            case BasicValueType.Float4E2M1:
                                _subWordParams[param.Index] = 1; // FP4 always emulated = 1 byte (nibble in low 4 bits)
                                _subWordFloat4Params.Add(param.Index);
                                break;
                            case BasicValueType.QInt4:
                                _subWordParams[param.Index] = 1; // packed 4-bit: registers as sub-word (atomic<u32>)
                                _subWordQInt4Params.Add(param.Index); // routes Load/Store to the 8-per-word nibble path
                                break;
                        }
                    }
                }

                if (isEmulatedF64)
                    _emulatedF64Params.Add(param.Index);
                else if (isEmulatedI64)
                    _emulatedI64Params.Add(param.Index);

                // DECISION: Does this param get its own binding, or is it packed?
                bool ownBinding = isView || isStruct || isAtomic;

                if (ownBinding)
                {
                    // --- OWN BINDING (views, structs, atomics) ---
                    // NOTE: read-only optimization (var<storage, read>) is disabled because
                    // algorithm kernels bind SubViews of the same temp buffer to multiple params.
                    // WebGPU rejects mixed read-only/read-write usage on the same buffer in one
                    // compute pass. Enabling this requires runtime buffer aliasing checks.
                    // A by-value struct parameter is never written and has a buffer of its own (the dispatcher's
                    // read-only scalar arena or a pooled buffer), so none of the aliasing above applies. It MUST be
                    // `read`: Tint's uniformity analysis treats every load from read_write storage as non-uniform, so
                    // a loop bounded by a struct field could not contain a barrier ("'storageBarrier' must only be
                    // called from uniform control flow"; SpawnDev.Codecs Vp8/Vp9EncodeWavefrontGroupKernel, whose
                    // diagonal loop starts at p.DiagAndRMin, 2026-10-26). _scalar_params is `read` for the same reason.
                    string accessMode = isStruct && !isView && !isAtomic ? "read" : "read_write";
                    string bindingWgslType = wgslType;

                    if (isEmulatedF64 || isEmulatedI64)
                    {
                        bindingWgslType = "u32"; // Raw bits storage
                    }
                    else if (_packedStructLayouts.TryGetValue(param.Index, out var declPsLayout))
                    {
                        // Packed struct: CPU-layout u32 packing (atomic when elements share words)
                        bindingWgslType = declPsLayout[0].ByteAddressed ? "atomic<u32>" : "u32";
                    }
                    else if (_subWordParams.ContainsKey(param.Index))
                    {
                        // Sub-word: packed 8/16-bit values in u32 words.
                        // Normally atomic<u32> because concurrent sub-word STORES race on the u32
                        // word (RMW). A read-only Float16 param (never written, own binding) has no
                        // such race, so it is declared plain array<u32> and read with a plain
                        // indexed load (still read_write access mode - the aliasing rules are about
                        // access mode, unchanged here; only the atomicLoad serialization is removed).
                        bindingWgslType = IsPlainSubWord(param.Index) ? "u32" : "atomic<u32>";
                    }

                    if (isAtomic)
                    {
                        // WGSL only supports atomic<i32> and atomic<u32>.
                        // Float atomics (f32/f16) must be stored as atomic<u32> (raw bits)
                        // and emulated via a CAS loop.
                        // Unsigned atomics also need atomic<u32> for correct min/max semantics.
                        if (_floatAtomicParameters.Contains(param.Index) ||
                            _unsignedAtomicParameters.Contains(param.Index))
                            bindingWgslType = "atomic<u32>";
                        else
                            bindingWgslType = $"atomic<{bindingWgslType}>";
                    }

                    // Direct-param coalesce: same-typed input-only direct ArrayView
                    // params may share a single binding. The leader emits the @binding
                    // decl with the group's shared name; non-leaders skip the decl and
                    // record their viewParamBindingIndices entry pointing to the leader's
                    // binding index. Each member's own LoadElementAddress emit uses the
                    // shared binding name (substitution happens in the LEA codegen via
                    // _directParamCoalesceMembership). (rc.16 direct-param coalesce, 2026-05-05.)
                    if (_directParamCoalesceMembership.TryGetValue(param.Index, out var dpGroup))
                    {
                        bool isDpLeader = _directParamCoalesceLeaders.Contains(param.Index);
                        if (isDpLeader)
                        {
                            // Override binding type to the group's chosen WGSL type.
                            bindingWgslType = dpGroup.BindingWgslType;
                            dpGroup.BindingIndex = bindingIdx;
                            builder.AppendLine($"// Param {param.Index}: direct ArrayView (COALESCE LEADER for {dpGroup.BindingName})");
                            // Use `read_write` storage class for consistency with body-struct
                            // coalesce leaders (line 1688) and direct view bindings
                            // (`accessMode` hardcoded to `read_write` because algorithm kernels
                            // alias SubViews — same rationale applies to coalesced bindings).
                            // WGSL `atomic<u32>` requires `read_write`; sub-word coalesce groups
                            // bind `array<atomic<u32>>` and would fail validation under `read`.
                            builder.AppendLine($"@group(0) @binding({bindingIdx}) var<storage, read_write> {dpGroup.BindingName} : array<{bindingWgslType}>;");
                            viewParamBindingIndices.Add((param.Index, bindingIdx));
                            bindingIdx++;
                        }
                        else
                        {
                            // Non-leader: share the leader's binding index. The leader is
                            // always processed first (we walk Method.Parameters in IR order
                            // and DecideCoalesceGroups assigns the lowest-index member as
                            // leader). Group.BindingIndex is set when the leader emits.
                            builder.AppendLine($"// Param {param.Index}: direct ArrayView (coalesced into {dpGroup.BindingName})");
                            viewParamBindingIndices.Add((param.Index, dpGroup.BindingIndex));
                        }
                        // Stride buffer for 2D/3D views — direct-param coalesce v1 excludes
                        // multi-dim views (DecideCoalesceGroups gates on !is2D && !is3D), so
                        // no stride buffer emission needed here.
                        continue;
                    }

                    var bindingDecl = $"@group(0) @binding({bindingIdx}) var<storage, {accessMode}> param{param.Index} : array<{bindingWgslType}>;";
                    builder.AppendLine(bindingDecl);
                    if (isView) _bindingElementWords[bindingIdx] = WordsPerIndexedElement(GetBufferElementType(param.ParameterType), bindingWgslType);
                    viewParamBindingIndices.Add((param.Index, bindingIdx));
                    bindingIdx++;

                    // Stride buffer for 2D/3D views
                    if (isView && isMultiDim && (is2DView || is3DView))
                    {
                        var strideDecl = $"@group(0) @binding({bindingIdx}) var<storage, read> param{param.Index}_stride : array<i32>;";
                        builder.AppendLine(strideDecl);
                        bindingIdx++;
                    }
                }

                else
                {
                    // --- PACKED SCALAR ---
                    // Determine how many u32 slots this scalar needs
                    int slotCount = 1; // default: 4 bytes
                    int byteSize = 4;
                    string scalarWgslType = wgslType;

                    if (isEmulatedF64)
                    {
                        slotCount = 2;
                        byteSize = 8;
                        scalarWgslType = "emu_f64";
                    }
                    else if (isEmulatedI64)
                    {
                        slotCount = 2;
                        byteSize = 8;
                        scalarWgslType = wgslType; // emu_i64 or emu_u64
                    }

                    var entry = new ScalarPackingEntry
                    {
                        ParamIndex = param.Index,
                        ByteOffset = scalarSlotOffset * 4,
                        ByteSize = byteSize,
                        WgslType = scalarWgslType,
                        IsEmulatedF64 = isEmulatedF64,
                        IsEmulatedI64 = isEmulatedI64,
                        IsStruct = false,
                    };
                    scalarManifest.Add(entry);
                    builder.AppendLine($"// -> Packed scalar at slot {scalarSlotOffset} ({slotCount} slots, type: {scalarWgslType})");

                    scalarSlotOffset += slotCount;
                }
            }

            // --- View Offset Entries ---
            // For each buffer binding, add a scalar packing entry to store the element offset.
            // This supports sub-views: the runtime packs contiguous.Index (element count) 
            // and the WGSL reads it from _scalar_params instead of hardcoding offset to 0.
            foreach (var (viewParamIndex, viewBindIdx) in viewParamBindingIndices)
            {
                // Detect coalesce-member view fields. For these, the offset is NOT a
                // sub-view's element offset of the bound buffer — it is the member's
                // offset within the SHARED coalesced buffer. Runtime computes it from
                // the running sum of preceding members' lengths.
                bool isCoalesceMemberOffset = false;
                int coalesceParamIdx = -1, coalesceFieldIdx = -1;
                if (viewParamIndex >= 1000)
                {
                    // Body-struct member: synthetic param index encoding.
                    int rp = (viewParamIndex / 1000) - 1;
                    int fi = viewParamIndex % 1000;
                    if (_coalesceMembership.ContainsKey((rp, fi)))
                    {
                        isCoalesceMemberOffset = true;
                        coalesceParamIdx = rp;
                        coalesceFieldIdx = fi;
                    }
                }
                else if (_directParamCoalesceMembership.ContainsKey(viewParamIndex))
                {
                    // Direct-param coalesce member: viewParamIndex IS the IR param index
                    // directly. Treat the same as body-struct coalesce — the runtime
                    // fills _scalar_params[slot] with the member's u32-slot offset
                    // within the shared coalesced buffer. (rc.16 direct-param coalesce.)
                    isCoalesceMemberOffset = true;
                    coalesceParamIdx = viewParamIndex; // re-used to mean the direct param index
                    coalesceFieldIdx = -1;             // sentinel: direct-param mode
                }

                var viewOffsetEntry = new ScalarPackingEntry
                {
                    ParamIndex = viewParamIndex,
                    ByteOffset = scalarSlotOffset * 4,
                    ByteSize = 4,
                    WgslType = "i32",
                    IsViewOffset = !isCoalesceMemberOffset,
                    IsCoalesceFieldOffset = isCoalesceMemberOffset,
                    ViewBindingIndex = viewBindIdx,
                    ViewElementWords = _bindingElementWords.TryGetValue(viewBindIdx, out int elementWords) ? elementWords : 1,
                    CoalesceBodyStructParamIndex = coalesceParamIdx,
                    CoalesceFieldIndex = coalesceFieldIdx,
                };
                scalarManifest.Add(viewOffsetEntry);
                // The body was generated with the slots ScanBodyStructParams reserved: a different slot here means the
                // kernel reads another value than the host packs there (silently wrong; Autolykos2.MineKernel, 5.4.28).
                if (_viewOffsetScalarSlots.TryGetValue(viewParamIndex, out int reservedOffsetSlot) && reservedOffsetSlot != scalarSlotOffset)
                    throw new InvalidOperationException(
                        $"WGSL scalar slots drifted: param{viewParamIndex}'s view offset was reserved at slot {reservedOffsetSlot}, the header put it at {scalarSlotOffset} ({Method.Name})");
                _viewOffsetScalarSlots[viewParamIndex] = scalarSlotOffset;
                builder.AppendLine($"// View offset for param{viewParamIndex} at scalar slot {scalarSlotOffset}{(isCoalesceMemberOffset ? " (coalesce member)" : "")}");

                // If this is a body struct view field (synthetic param index >= 1000),
                // propagate the slot to BodyStructFieldInfo so LoadElementAddress can use it.
                if (viewParamIndex >= 1000)
                {
                    int realParamIndex = (viewParamIndex / 1000) - 1;
                    int fieldIndex = viewParamIndex % 1000;
                    if (_bodyStructParams.TryGetValue(realParamIndex, out var bsFields)
                        && fieldIndex < bsFields.Count)
                    {
                        bsFields[fieldIndex].ViewOffsetSlot = scalarSlotOffset;
                    }
                }
                scalarSlotOffset++;

                // Packed-4-bit DIRECT view params (viewParamIndex < 1000) get a true-element-count slot
                // right after the offset slot - reserved in the header pass (~930), which keys this dict.
                // GetViewLength reads it instead of arrayLength*8 (the word-boundary round-up). Body-struct
                // packed views use the ViewCountSlot path below (>= 1000). MUST match the reservation order.
                if (viewParamIndex < 1000 && _viewCountScalarSlots.ContainsKey(viewParamIndex))
                {
                    var dpCountEntry = new ScalarPackingEntry
                    {
                        ParamIndex = viewParamIndex,
                        ByteOffset = scalarSlotOffset * 4,
                        ByteSize = 4,
                        WgslType = "u32",
                        IsViewCount = true,
                        // a coalesce member shares the leader's binding: its own count rides under -(param + 1)
                        ViewCountBindingIndex = _directParamCoalesceMembership.ContainsKey(viewParamIndex)
                            ? -(viewParamIndex + 1) : viewBindIdx,
                    };
                    scalarManifest.Add(dpCountEntry);
                    if (_viewCountScalarSlots[viewParamIndex] != scalarSlotOffset)
                        throw new InvalidOperationException(
                            $"WGSL scalar slots drifted: param{viewParamIndex}'s view count was reserved at slot {_viewCountScalarSlots[viewParamIndex]}, the header put it at {scalarSlotOffset} ({Method.Name})");
                    _viewCountScalarSlots[viewParamIndex] = scalarSlotOffset;
                    builder.AppendLine($"// View element count for direct packed-4-bit / sub-word param{viewParamIndex} at scalar slot {scalarSlotOffset}");
                    scalarSlotOffset++;
                }

                // For packed-struct body-struct view fields, also add an element COUNT slot.
                // arrayLength() returns CPU-allocation-size/4 u32s, not the logical element count,
                // because CPU element size != GPU packed element size. So we send the true count
                // from the CPU in a dedicated scalar slot.
                if (viewParamIndex >= 1000)
                {
                    int realParamIndex2 = (viewParamIndex / 1000) - 1;
                    int fieldIndex2 = viewParamIndex % 1000;
                    // Same set as the slot RESERVATION in ScanBodyStructParams: EVERY body-struct view field gets a
                    // true-element-count slot. Both passes MUST agree or the scalar layout desyncs from the host.
                    var f4Ent = (_bodyStructParams.TryGetValue(realParamIndex2, out var bsf2Ent)
                        && fieldIndex2 < bsf2Ent.Count) ? bsf2Ent[fieldIndex2] : null;
                    if (f4Ent != null)
                    {
                        var countEntry = new ScalarPackingEntry
                        {
                            ParamIndex = viewParamIndex,
                            ByteOffset = scalarSlotOffset * 4,
                            ByteSize = 4,
                            WgslType = "u32",
                            IsViewCount = true,
                            ViewCountBindingIndex = viewBindIdx,
                        };
                        scalarManifest.Add(countEntry);
                        builder.AppendLine($"// View element count for param{viewParamIndex} (packed struct) at scalar slot {scalarSlotOffset}");

                        if (_bodyStructParams.TryGetValue(realParamIndex2, out var bsFields2)
                            && fieldIndex2 < bsFields2.Count)
                        {
                            bsFields2[fieldIndex2].ViewCountSlot = scalarSlotOffset;
                            // Propagate to associated metadata (length) fields
                            string viewBindName2 = $"param{realParamIndex2}_f{fieldIndex2}";
                            foreach (var metaField2 in bsFields2)
                            {
                                if (metaField2.IsViewMetadata && metaField2.AssociatedViewBindingName == viewBindName2)
                                    metaField2.ViewCountSlot = scalarSlotOffset;
                            }
                        }
                        scalarSlotOffset++;
                    }
                }
                // (v1) No per-member ViewCount slot for direct-param coalesce members.
                // Pre-body slot allocation in ScanBodyStructParams reserves 1 slot per direct
                // view param (the offset slot). Adding a count slot here would advance
                // GenerateHeader's scalarSlotOffset by 2 per member while pre-body advances
                // by 1, drifting all subsequent members' slot indices. A correct fix needs
                // count-slot pre-allocation in ScanBodyStructParams, but DecideCoalesceGroups
                // runs AFTER ScanBodyStructParams so coalesce membership is unknown there.
                // (5.4.7: fixed by ReserveCoalesceMemberCountSlots - the count slots of coalesce members follow
                // every scanned slot and are added after this loop.)
            }
            if (_coalesceCountSlots.Count > 0)
            {
                if (scalarSlotOffset != _scalarSlotsAfterScan)
                    throw new InvalidOperationException(
                        $"WGSL scalar slots drifted: header pass ended at {scalarSlotOffset}, reservation at {_scalarSlotsAfterScan} ({Method.Name})");
                foreach (var (paramIndex, slot) in _coalesceCountSlots.OrderBy(kv => kv.Value))
                {
                    scalarManifest.Add(new ScalarPackingEntry
                    {
                        ParamIndex = paramIndex,
                        ByteOffset = slot * 4,
                        ByteSize = 4,
                        WgslType = "u32",
                        IsViewCount = true,
                        ViewCountBindingIndex = -(paramIndex + 1),
                    });
                    builder.AppendLine($"// View element count for coalesce member param{paramIndex} at scalar slot {slot}");
                    scalarSlotOffset = slot + 1;
                }
            }

            // The opaque zero (WGSLCodeGenerator.FunctionArrayIndex): every body has been generated (CodeGeneratorBackend
            // runs all GenerateCode before any GenerateHeader), so the flag is final. Its slot follows every other one.
            if (System.Threading.Volatile.Read(ref _generatorArgs.OpaqueZero[0]) != 0)
            {
                int zeroSlot = 0;
                foreach (var e in scalarManifest) zeroSlot = Math.Max(zeroSlot, e.ByteOffset / 4 + e.SlotCount);
                zeroSlot = Math.Max(zeroSlot, scalarSlotOffset);
                scalarManifest.Add(new ScalarPackingEntry
                {
                    ParamIndex = -3, ByteOffset = zeroSlot * 4, ByteSize = 4, WgslType = "u32", IsZeroSlot = true,
                });
                _generatorArgs.OpaqueZero[1] = zeroSlot;
                _bodyReferencesScalarParams = true;
                builder.AppendLine($"// Opaque zero for function-scope array indices at scalar slot {zeroSlot}");
                builder.AppendLine("var<private> _ilgpu_oz : i32;");
            }

            // Emit the single packed scalar binding (if any scalars were packed)
            // GenerateHeader runs AFTER body generation, so Builder already contains
            // the full function body. If _scalar_params[ is never referenced in the
            // body, Chrome's WebGPU auto-layout will strip the unused binding from the
            // bind group layout, causing a mismatch when the runtime creates entries
            // for it. Skip the declaration entirely to keep layout and bind group in sync.
            if (scalarManifest.Count > 0)
            {
                if (_bodyReferencesScalarParams)
                {
                    builder.AppendLine($"@group(0) @binding({bindingIdx}) var<storage, read> _scalar_params : array<u32>;");
                    bindingIdx++;

                    // Store manifest in generator args for the compiled kernel
                    foreach (var entry in scalarManifest)
                        _generatorArgs.ScalarPackingManifest.Add(entry);

                    foreach (var entry in scalarManifest)
                        if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-Manifest] ParamIndex={entry.ParamIndex}, ByteOffset={entry.ByteOffset}, ByteSize={entry.ByteSize}, WgslType={entry.WgslType}");
                }
                else
                {
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WGSL] Skipping unused _scalar_params binding — body does not reference it");
                }
            }

            // Emit spinlock companion buffers for i64/f64 Min/Max/Exchange atomics.
            // One lock buffer per (ParamIdx, FieldIdx) pair. One atomic<u32> per emulated-64 element.
            // Emission order must match runtime's OrderBy in WebGPUAccelerator.
            foreach (var key in _i64SpinlockParams.OrderBy(x => x.ParamIdx).ThenBy(x => x.FieldIdx))
            {
                var lockName = key.FieldIdx >= 0
                    ? $"_lock_bs{key.ParamIdx}_f{key.FieldIdx}"
                    : $"_lock_param{key.ParamIdx}";
                _lockBufferNames[key] = lockName;
                builder.AppendLine($"@group(0) @binding({bindingIdx}) var<storage, read_write> {lockName} : array<atomic<u32>>;");
                if (key.FieldIdx >= 0)
                    builder.AppendLine($"// Spinlock buffer for i64/f64 Min/Max/Exchange on body-struct param{key.ParamIdx} field{key.FieldIdx}");
                else
                    builder.AppendLine($"// Spinlock buffer for i64/f64 Min/Max/Exchange on param{key.ParamIdx}");
                bindingIdx++;
                _generatorArgs.I64SpinlockParamIndices.Add(key);
            }

            // Record expected binding count for runtime validation (bind group must match WGSL layout)
            _generatorArgs.ExpectedBindingCountHolder[0] = bindingIdx;

            // Export coalesce manifest so the runtime knows which body-struct view fields
            // share which storage-buffer binding. The dispatcher concatenates each member's
            // GPU buffer data into the shared binding's GPU buffer at dispatch time.
            foreach (var grp in _coalesceGroups)
                _generatorArgs.CoalesceManifest.Add(grp);

            // Store manifest locally for SetupParameterBindings()
            _scalarManifest = scalarManifest;

            builder.AppendLine();

            // Emit shared memory allocations (static) via SharedMemoryResolver.
            // Uses SharedMemoryResolver (from backendContext.SharedAllocations) instead of
            // Allocas.SharedAllocations because the kernel's own Allocas may be EMPTY
            // when shared memory is allocated inside helper functions (e.g., reduction).
            var resolver = _generatorArgs.SharedMemoryResolver;
            foreach (var shared in _atomicSharedAllocas)
                if (valueVariables.TryGetValue(shared, out var sharedVar))
                    resolver.MarkAtomic(sharedVar.Name, Method.Name);
            resolver.EmitStaticDeclarations(builder, TypeGenerator, (allocaNode, varName, wgslType) =>
            {
                valueVariables[allocaNode] = new Variable(varName, wgslType);
                declaredVariables.Add(varName);
            });

            // Register kernel's own shared allocas (may be different object instances).
            resolver.RegisterKernelAllocas(
                Allocas.SharedAllocations,
                TypeGenerator,
                (allocaNode, varName, wgslType) =>
                {
                    valueVariables[allocaNode] = new Variable(varName, wgslType);
                },
                (name, allocaValue) => valueVariables.Any(kv => kv.Value.Name == name && kv.Key != allocaValue));

            // Emit dynamic shared memory allocations using pipeline-overridable constants
            resolver.EmitDynamicDeclarations(
                DynamicSharedAllocations,
                builder,
                TypeGenerator,
                loadVariable: (alloca) => Load(alloca).Name,
                markDeclared: (name) => declaredVariables.Add(name));

            // Copy dynamic overrides to the local list and generator args
            foreach (var overrideInfo in resolver.DynamicOverrides)
            {
                _dynamicSharedOverrides.Add(overrideInfo);
                _generatorArgs.DynamicSharedOverrides.Add(overrideInfo);
            }

            // Emit synthetic workgroup variables (broadcast, shuffle, group reduce)
            SharedMemoryResolver.EmitSyntheticWorkgroupVariables(
                new SyntheticWorkgroupConfig
                {
                    UsesBroadcast = _usesBroadcast,
                    BroadcastType = _broadcastType,
                    UsesPredicateBarrier = _usesPredicateBarrier,
                    UsesWarpShuffleEmulation = UsesWarpShuffleEmulation,
                    UsesSubgroupsWithoutHardwareSupport = _usesSubgroups && !Backend.HasSubgroups,
                    UsesGroupReduce = _usesGroupReduce
                },
                builder);

            // NOTE: ALL builtins use 'let' bindings inside main() instead of var<private>.
            // var<private> is treated as "possibly non-uniform" by WGSL's uniformity analysis,
            // which breaks workgroupBarrier() calls in kernels branching on these values.
            // Since all helper functions are inlined into main(), let bindings are accessible
            // everywhere. 'let' preserves uniformity from @builtin params (for group_id,
            // num_workgroups) and gives the validator better tracking for local_id etc.
            // workgroup_size MUST be a const (not var<private>) for WGSL uniformity analysis.
            // var<private> is considered non-uniform, which breaks workgroupBarrier() calls.
            // Use the actual group size from KernelSpecialization when available.
            // Emit a placeholder for const workgroup_size. The actual value is resolved in
            // GenerateCode() AFTER shared memory allocations are known (needed for inference).
            // Both @workgroup_size and the const workgroup_size variable MUST agree.
            builder.AppendLine("/*__WGSL_CONST_WORKGROUP_SIZE_PLACEHOLDER__*/");
            // Declaration of _uf_break_flag (the workgroupUniformLoad carrier of a non-uniform loop break) is only known
            // to be needed after the body is generated; WebGPUBackend resolves this placeholder.
            builder.AppendLine("/*__WGSL_UNIFORM_BREAK_FLAG_PLACEHOLDER__*/");

            builder.AppendLine();
        }

        /// <summary>
        /// Scans the method for Broadcast, subgroup, and barrier IR nodes to determine what features are needed.
        /// Sets _usesBroadcast (for shared memory temp), _usesSubgroups (for enable subgroups directive),
        /// and _usesBarriers (for uniformity-sensitive range check decisions).
        /// Called early in GenerateCode() so flags are available before SetupIndexVariables().
        /// </summary>
        private void ScanForSubgroupAndBroadcastUsage()
        {
            _usesBroadcast = false;
            _usesPredicateBarrier = false;
            _usesSubgroups = false;
            _usesBarriers = false;

            // Scan the kernel method, all inlined helper methods, AND all non-inlined
            // (standalone fn def) helpers for subgroup/barrier usage. Inlined helpers
            // become part of the main shader so their IR affects uniformity directly;
            // non-inlined helpers also affect feature flags because the kernel still
            // calls them and any subgroup/broadcast use inside them must be visible
            // to enable-subgroups + uniformity decisions. (rc.16 Bug D follow-up.)
            var methodsToScan = new List<Method> { Method };
            foreach (var (helperMethod, _) in _generatorArgs.HelperMethods)
                methodsToScan.Add(helperMethod);
            foreach (var nonInlineMethod in _generatorArgs.NonInlineMethods)
                methodsToScan.Add(nonInlineMethod);

            foreach (var method in methodsToScan)
            {
                foreach (var block in method.Blocks)
                {
                    foreach (var entry in block)
                    {
                        switch (entry.Value)
                        {
                            case global::ILGPU.IR.Values.Broadcast broadcast:
                                if (broadcast.Kind == global::ILGPU.IR.Values.BroadcastKind.GroupLevel)
                                {
                                    _usesBroadcast = true;
                                    _broadcastType = TypeGenerator[broadcast.Type];
                                }
                                else
                                    _usesSubgroups = true; // warp-level broadcast uses subgroupBroadcastFirst
                                break;
                            case global::ILGPU.IR.Values.WarpShuffle:
                            case global::ILGPU.IR.Values.SubWarpShuffle:
                            case global::ILGPU.IR.Values.LaneIdxValue:
                            case global::ILGPU.IR.Values.WarpSizeValue:
                                _usesSubgroups = true;
                                break;
                            case global::ILGPU.IR.Values.PredicateBarrier:
                                _usesPredicateBarrier = true;
                                _usesBarriers = true;
                                break;
                            case global::ILGPU.IR.Values.Barrier:
                            case global::ILGPU.IR.Values.MemoryBarrier:
                                _usesBarriers = true;
                                break;
                        }
                    }
                }
            }
        }

        /// <summary>
        /// Override MethodCall to inline helper functions (e.g., scan/reduce algorithm helpers)
        /// directly into the kernel. Helper functions that use workgroupBarrier() cannot be
        /// called as separate WGSL functions because WGSL requires all threads to reach barriers
        /// uniformly. Calling a barrier-using function from conditional code causes GPU deadlock.
        /// 
        /// This mirrors the Wasm backend's inlining approach: instead of emitting a function call,
        /// we walk the helper method's IR blocks and emit their code inline at the call site.
        /// </summary>
        public override void GenerateCode(MethodCall methodCall)
        {
            var targetMethod = methodCall.Target;

            // A helper taking views of kernel parameters: one fn per binding tuple (WGSLKernelFunctionGenerator.ViewHelpers.cs)
            if (TryEmitMonomorphizedHelperCall(methodCall))
                return;

            // Check if this is a helper function we should inline
            if (_generatorArgs.HelperMethods.TryGetValue(targetMethod, out var helperAllocas))
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-Inline] Inlining helper: {targetMethod.Name} (id={targetMethod.Id}, {targetMethod.Parameters.Count} params, {methodCall.Nodes.Length} args)");

                // Step 1: Map call arguments to helper's parameters in valueVariables.
                // This ensures that when the inlined code calls Load(param), it resolves
                // to the caller's argument variable.
                for (int i = 0; i < targetMethod.Parameters.Count && i < methodCall.Nodes.Length; i++)
                {
                    var param = targetMethod.Parameters[i];
                    var arg = methodCall.Nodes[i].Resolve();

                    // Load the argument to get its Variable, then register the parameter
                    // to point to the same Variable
                    var argVar = Load(arg);
                    valueVariables[param] = argVar;
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-Inline]   param[{i}] '{param}' -> {argVar.Name}");
                }

                // Step 2: Allocate result variable if the call has a non-void return
                Variable? resultVar = null;
                if (!methodCall.Type.IsVoidType)
                {
                    resultVar = Load(methodCall);
                    Declare(resultVar);
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-Inline]   result -> {resultVar.Name}");
                }

                // Step 2.5: Set up the helper's local allocations (accumulators, loop counters, etc.)
                // Without this, the helper's local variables would not be registered in valueVariables,
                // causing the inlined code to create fresh variables instead of using the correct ones.
                if (helperAllocas.LocalAllocations.Length > 0)
                {
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-Inline]   Setting up {helperAllocas.LocalAllocations.Length} local allocations");
                    SetupAllocations(helperAllocas.LocalAllocations, MemoryAddressSpace.Local);
                }

                // Step 2.6: Register helper's shared memory alloca references via SharedMemoryResolver.
                // The helper's IR may reference shared Alloca nodes that are different object
                // instances from those in the resolver. Pre-register them here so that
                // Load() finds the correct module-scope variable without relying on the fallback.
                _generatorArgs.SharedMemoryResolver.RegisterHelperAllocas(
                    helperAllocas.SharedAllocations,
                    TypeGenerator,
                    (allocaNode, varName, wgslType) =>
                    {
                        valueVariables[allocaNode] = new Variable(varName, wgslType);
                    });

                // Step 3: Walk the helper's IR blocks and emit their code inline.
                // We handle single-block helpers directly, and multi-block helpers
                // using the same GenerateStructuredCode approach as the kernel.
                var blocks = targetMethod.Blocks;
                var blockList = blocks.ToList();

                // CRITICAL: Disable state machine mode during inlining.
                // When IsStateMachineActive=true, Declare() defers vars to VariableBuilder.
                // But the kernel's hoisting pass already flushed VariableBuilder, so new vars
                // added during inlining would be lost (never emitted in WGSL).
                // Setting to false makes Declare() emit 'var' declarations inline.
                var savedStateMachineActive = IsStateMachineActive;
                IsStateMachineActive = false;

                // CRITICAL FIX: Save declaredVariables state before inlining.
                // When a helper is inlined multiple times in the same kernel, the { } block-
                // scoped `var` declarations from the first inlining are invisible to later blocks.
                // But declaredVariables persists across inlinings, so Declare() skips the `var`
                // on the 2nd+ inlining → "unresolved value" errors (v_199, v_64, v_195).
                // Fix: snapshot declaredVariables before each inlining and restore after,
                // so scoped `var` declarations can be re-emitted in subsequent inlinings.
                var savedDeclaredVariables = new HashSet<string>(declaredVariables);
                var savedEmittedLetBindings = new HashSet<string>(_emittedLetBindings);

                // Variable names: varCounter only ever grows, so an inlined helper's names never repeat one the kernel's
                // hoisting pass pre-declared at function scope (e.g. `var v_214 : bool` then an i32 `v_214` inside the
                // { } block: type mismatch). It used to jump to 10000 x (inlining count) and drop back afterwards, which
                // collided as soon as a body passed 10,000 values (SpawnDev.Codecs' VP9 InverseTransformAdd emitted as a
                // function: two `v_30002` of different types in one fn, 2026-11-09).
                _inlineCounter++;

                // Also remove helper's IR values from valueVariables so Load() allocates
                // fresh variable names for each inlining (avoids name collisions in { } scopes).
                foreach (var block in blockList)
                    foreach (var valueEntry in block)
                        valueVariables.Remove(valueEntry.Value);

                AppendLine($"// --- BEGIN inlined helper: {targetMethod.Name} ---");
                AppendLine("{"); // Block-scope all let bindings to prevent redeclaration

                if (blockList.Count <= 1)
                {
                    // Single block: emit values inline
                    if (blockList.Count == 1)
                    {
                        var block = blockList[0];
                        foreach (var valueEntry in block)
                        {
                            GenerateCodeFor(valueEntry.Value);
                        }
                        // Handle terminator separately (not in enumeration)
                        if (block.Terminator is ReturnTerminator ret)
                        {
                            if (resultVar != null && !ret.IsVoidReturn)
                            {
                                var retVal = Load(ret.ReturnValue.Resolve());
                                AppendLine($"{resultVar} = {retVal};");
                            }
                            // Don't emit the actual return — we're inlining, not returning
                        }
                    }
                }
                else
                {
                    // Multi-block helper: use post-dominator-based structured code generation.
                    // This maintains uniform control flow for barriers.
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-Inline] Multi-block helper with {blockList.Count} blocks");

                    // Save the current Method context — GenerateStructuredCode uses Method
                    // internally, but we need to process the helper's blocks, not the kernel's.
                    // Since GenerateStructuredCode takes explicit block parameters, we
                    // generate code by walking blocks directly with the same approach.
                    InlineMultiBlockHelper(targetMethod, blockList, resultVar);
                }

                AppendLine("}"); // End block scope for inlined helper
                AppendLine($"// --- END inlined helper: {targetMethod.Name} ---");

                // Restore state machine mode
                IsStateMachineActive = savedStateMachineActive;

                // Restore declaredVariables and _emittedLetBindings so the next inlining
                // of the same helper can re-emit { }-scoped var/let declarations.
                // Both are readonly, so we remove entries added during inlining.
                declaredVariables.ExceptWith(declaredVariables.Except(savedDeclaredVariables).ToList());
                _emittedLetBindings.ExceptWith(_emittedLetBindings.Except(savedEmittedLetBindings).ToList());
                return;
            }

            // rc.16 work-in-progress: re-activating the rc.14 fn-call branch.
            // For methods that the IR Inliner skipped (NoInlining / body-size
            // cap) and that aren't intrinsics/external, emit a real WGSL fn
            // call to the standalone fn definition produced by
            // WGSLFunctionGenerator. Tracks `Plans/rc16-fn-def-codegen-harden.md`.
            if (targetMethod.HasImplementation
                && !targetMethod.HasFlags(MethodFlags.External)
                && !targetMethod.HasFlags(MethodFlags.Intrinsic))
            {
                EmitNonInlinedMethodCall(methodCall);
                return;
            }

            // Fall through to base class for non-helper calls (intrinsics, math, etc.)
            base.GenerateCode(methodCall);
        }

        /// <summary>
        /// Emits a real WGSL function call for a method whose body lives in a
        /// module-scope `fn` definition (not inlined into the kernel).
        ///
        /// The fn name is derived via <see cref="WGSLFunctionGenerator.GetMethodName"/>
        /// so call sites match the definition emitted by the function generator.
        /// Arguments are passed positionally by their already-computed Variable
        /// names; void-return calls emit a bare statement, value-return calls
        /// emit `let target = fn_name(args...);`.
        /// </summary>
        private void EmitNonInlinedMethodCall(MethodCall methodCall)
        {
            var fnName = WGSLFunctionGenerator.GetMethodName(methodCall.Target);
            var callee = methodCall.Target;

            var argStrs = new List<string>(methodCall.Count);
            // Coalesce-aware emit (local.15+): when args reference coalesced kernel
            // params, the helper's signature collapses each group into 1 leader ptr +
            // N per-member offsets. Emit the leader binding ref ONCE per group, then
            // emit the per-member offset for every coalesced arg. Non-coalesced args
            // emit normally.
            var emittedLeaderGroups = new HashSet<string>();
            for (int i = 0; i < methodCall.Count; i++)
            {
                var argResolved = methodCall.Nodes[i].Resolve();
                var argParam = ResolveToParameter(argResolved);
                if (argParam != null
                    && _generatorArgs.HelperParamCoalesceInfo.TryGetValue((callee, i), out var coalEntry))
                {
                    // Emit leader binding ref ONCE per group.
                    if (coalEntry.IsLeader && !emittedLeaderGroups.Contains(coalEntry.LeaderBindingName))
                    {
                        emittedLeaderGroups.Add(coalEntry.LeaderBindingName);
                        argStrs.Add($"&{coalEntry.LeaderBindingName}");
                        _bodyReferencesScalarParams = true;
                    }
                    // Always emit per-member offset (i32 element index into the leader).
                    int voSlot = coalEntry.OffsetScalarSlot;
                    if (voSlot >= 0)
                    {
                        argStrs.Add($"i32(_scalar_params[{voSlot}])");
                        _bodyReferencesScalarParams = true;
                    }
                    else
                    {
                        // No offset slot recorded — defensive fallback to 0.
                        argStrs.Add("0");
                    }
                    continue;
                }

                var argVar = Load(methodCall[i]);
                argStrs.Add(argVar.ToString());
            }
            string argList = string.Join(", ", argStrs);

            if (methodCall.Type.IsVoidType)
            {
                AppendLine($"{fnName}({argList});");
                return;
            }

            var target = Load(methodCall);
            Declare(target);
            AppendLine($"{target} = {fnName}({argList});");
        }

        /// <summary>
        /// Inline a multi-block helper method using STRUCTURED control flow.
        /// 
        /// CRITICAL: We CANNOT use a loop/switch state machine here because it violates
        /// WGSL's barrier uniformity requirement. Different threads would reach
        /// workgroupBarrier() at different loop iterations (e.g., thread 0 doing a 
        /// sequential reduction loop vs threads 1-63 skipping to the final barrier).
        /// 
        /// Instead, we use the same recursive structured code generation approach as 
        /// the kernel's GenerateStructuredCode: build post-dominators for the helper's
        /// CFG, then recursively emit if/else for IfBranch terminators, 
        /// loop { } for back-edges, and flat code for UnconditionalBranch.
        /// This ensures barriers appear at the SAME textual depth for ALL threads.
        /// </summary>
        private void InlineMultiBlockHelper(Method helperMethod, List<BasicBlock> blockList, Variable? resultVar)
        {
            // Build post-dominators from the helper's blocks to find merge points
            var helperCfg = helperMethod.Blocks.CreateCFG();
            var helperPostDom = helperCfg.Blocks.CreatePostDominators();
            
            // Track which blocks have been visited to avoid double-emission
            var helperVisited = new HashSet<BasicBlock>();
            
            // Track loop headers: a back-edge from B→A where A dominates B means A is a loop header
            var loopHeaders = new HashSet<BasicBlock>();
            foreach (var block in blockList)
            {
                if (block.Terminator is UnconditionalBranch ub && blockList.IndexOf(ub.Target) <= blockList.IndexOf(block))
                    loopHeaders.Add(ub.Target);
                if (block.Terminator is IfBranch ifb)
                {
                    if (blockList.IndexOf(ifb.TrueTarget) <= blockList.IndexOf(block))
                        loopHeaders.Add(ifb.TrueTarget);
                    if (blockList.IndexOf(ifb.FalseTarget) <= blockList.IndexOf(block))
                        loopHeaders.Add(ifb.FalseTarget);
                }
            }
            
            // Pre-declare ALL phi variables from the helper's blocks.
            // CRITICAL: Phi variables are shared across branches (e.g., used in both
            // if and else sides of a structured if/else). If we rely on lazy declaration
            // inside PushPhiValues, the var may be declared inside one branch scope
            // but referenced from the other branch or after the merge — a WGSL scoping
            // violation. Pre-declaring them here ensures they're at the correct outer scope.
            foreach (var block in blockList)
            {
                foreach (var valueEntry in block)
                {
                    if (valueEntry.Value is PhiValue phi)
                    {
                        var phiVar = Load(phi);
                        Declare(phiVar);
                    }
                    else break; // Phis are always at the start of a block
                }
            }
            
            // Recursively emit structured code starting from the entry block
            InlineStructuredBlock(blockList[0], null, helperPostDom, helperVisited, loopHeaders, resultVar);
        }
        
        /// <summary>
        /// Recursively generates structured WGSL code for an inlined helper block.
        /// This mirrors the kernel's GenerateStructuredCode pattern.
        /// </summary>
        /// <summary>
        /// Stack of loop exit targets. When inside a loop, any unconditional branch
        /// to the loop's exit block should emit "break;" instead of recursing.
        /// Pushed when entering a loop header, popped when exiting.
        /// </summary>
        private readonly Stack<BasicBlock> _loopExitStack = new();

        /// <summary>Return-aware if/else merges for the kernel walker (reachability cached per kernel).</summary>
        private SpawnDev.ILGPU.CodeGen.StructuredReturnMerge? _returnMerge;

        /// <summary>
        /// The current loop's header exit target. Set by GenerateLoopConstruct so that
        /// EmitIntermediateBlocksToExit can distinguish body-break-specific blocks from
        /// the shared merge block. Body-break exit chain blocks whose code is NOT the
        /// header exit target get emitted inside the break scope and marked visited.
        /// </summary>
        private BasicBlock? _currentLoopHeaderExitTarget;

        /// <summary>
        /// Per emitted loop: its normal exit (the header's exit target, where post-loop code starts) and the
        /// OTHER exit destinations a body break can take. A structured `break` always resumes at the normal
        /// exit, so a break whose destination is elsewhere - past later code, or out of an enclosing loop too
        /// (an early <c>return</c> from nested loops in an inlined helper) - sets <see cref="LoopExitInfo.Flag"/>
        /// to its 1-based index in <see cref="LoopExitInfo.Divergent"/> and breaks; after the loop an if-chain on
        /// the flag runs each destination's code (or exits the enclosing loop the same way). Before this, such
        /// a break ran the normal post-loop code anyway: silently wrong results on WebGPU (CPU/CUDA/OpenCL/Wasm
        /// correct). Regression tests: <c>HelperCodegen_EarlyReturnSkipsLaterLoop_CallerBranches</c>,
        /// <c>HelperCodegen_AddressParams_LocalMemoryViews_ManyCallSites</c>.
        /// </summary>
        private sealed class LoopExitInfo
        {
            public BasicBlock? HeaderExit;
            public BasicBlock? NormalExit;
            public string Flag = "";
            public string SentinelLine = "";
            public readonly List<BasicBlock> Divergent = new();
        }
        private readonly Dictionary<Loops<ReversePostOrder, Forwards>.Node, LoopExitInfo> _loopExitInfo = new();
        private int _loopExitFlagCounter;

        private void InlineStructuredBlock(
            BasicBlock current,
            BasicBlock? stop,
            global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> postDom,
            HashSet<BasicBlock> visited,
            HashSet<BasicBlock> loopHeaders,
            Variable? resultVar)
        {
            if (current == null || current == stop || visited.Contains(current)) return;
            visited.Add(current);
            
            // If this is a loop header, wrap in a WGSL loop
            bool isLoopHeader = loopHeaders.Contains(current);
            if (isLoopHeader)
            {
                AppendLine("loop {");
                PushIndent();
            }
            
            // Emit the block's non-terminator values
            foreach (var valueEntry in current)
            {
                GenerateCodeFor(valueEntry.Value);
            }
            
            // Handle the block's terminator
            var terminator = current.Terminator;
            
            if (terminator is ReturnTerminator ret)
            {
                if (resultVar != null && !ret.IsVoidReturn)
                {
                    var retVal = Load(ret.ReturnValue.Resolve());
                    AppendLine($"{resultVar} = {retVal};");
                }
                // No code needed after return — structured flow naturally ends
                if (isLoopHeader)
                {
                    AppendLine("break;");
                    PopIndent();
                    AppendLine("}");
                }
            }
            else if (terminator is UnconditionalBranch ub)
            {
                PushPhiValues(ub);

                // Check if this branch exits a loop (targets a loop exit block).
                // This handles "break from inside if-block within a loop" — the PHI
                // values were pushed above, now we need to emit the actual "break;".
                bool isLoopExit = _loopExitStack.Count > 0 && _loopExitStack.Contains(ub.Target);

                if (isLoopExit)
                {
                    // Branch exits the enclosing loop — emit break
                    AppendLine("break;");
                    if (isLoopHeader)
                    {
                        PopIndent();
                        AppendLine("}");
                    }
                }
                else if (visited.Contains(ub.Target))
                {
                    // Back-edge: continue the loop (implicit in WGSL loop)
                    AppendLine("// loop continue (back-edge)");
                    if (isLoopHeader)
                    {
                        PopIndent();
                        AppendLine("}");
                    }
                }
                else
                {
                    // Forward edge: continue structured flow
                    if (isLoopHeader)
                    {
                        PopIndent();
                        AppendLine("}");
                    }
                    InlineStructuredBlock(ub.Target, stop, postDom, visited, loopHeaders, resultVar);
                }
            }
            else if (terminator is IfBranch ifb)
            {
                var trueTarget = ifb.TrueTarget;
                var falseTarget = ifb.FalseTarget;
                
                // Find the merge point where both branches converge
                var merge = postDom.GetImmediateDominator(current);
                
                var cond = Load(ifb.Condition.Resolve());
                
                // LOOP HEADER with IfBranch: one branch is the loop body (back-edge),
                // the other exits the loop. Emit as: if(!exitCond){break;} bodyCode;
                if (isLoopHeader)
                {
                    bool trueIsBackEdge = visited.Contains(trueTarget) || loopHeaders.Contains(trueTarget);
                    bool falseIsBackEdge = visited.Contains(falseTarget) || loopHeaders.Contains(falseTarget);
                    
                    BasicBlock bodyTarget, exitTarget;
                    string breakCond;
                    
                    if (!trueIsBackEdge && falseIsBackEdge)
                    {
                        // True exits, false continues → break if condition is true
                        bodyTarget = falseTarget;
                        exitTarget = trueTarget;
                        breakCond = $"{cond}";
                    }
                    else if (trueIsBackEdge && !falseIsBackEdge)
                    {
                        // False exits, true continues → break if condition is false
                        bodyTarget = trueTarget;
                        exitTarget = falseTarget;
                        breakCond = $"!{cond}";
                    }
                    else
                    {
                        // Both or neither are back-edges (unusual) — figure out by
                        // checking which target has already been visited
                        // Default: treat true as body
                        bodyTarget = trueTarget;
                        exitTarget = falseTarget;
                        breakCond = $"!{cond}";
                    }
                    
                    // Emit break condition
                    PushPhiValues(ifb, exitTarget);
                    AppendLine($"if ({breakCond}) {{ break; }}");
                    
                    // Emit phi values for loop body
                    PushPhiValues(ifb, bodyTarget);
                    
                    // Track loop exit so inner unconditional branches to it emit "break;"
                    _loopExitStack.Push(exitTarget);

                    // Emit loop body (recurse into body target, stop at this loop header)
                    if (!visited.Contains(bodyTarget))
                    {
                        InlineStructuredBlock(bodyTarget, current, postDom, visited, loopHeaders, resultVar);
                    }

                    _loopExitStack.Pop();

                    // Close the loop
                    PopIndent();
                    AppendLine("}"); // end loop { }
                    
                    // Emit exit path code AFTER the loop
                    if (!visited.Contains(exitTarget))
                    {
                        InlineStructuredBlock(exitTarget, stop, postDom, visited, loopHeaders, resultVar);
                    }
                    
                    // Continue from merge point (if different from exit target)
                    if (merge != null && merge != stop && !visited.Contains(merge))
                    {
                        InlineStructuredBlock(merge, stop, postDom, visited, loopHeaders, resultVar);
                    }
                }
                else
                {
                    // Non-loop IfBranch: standard structured if/else
                    // Save visited state before true branch for short-circuit patterns
                    var visitedBeforeTrueBranch = new HashSet<BasicBlock>(visited);
                    
                    // Push phi values for true branch
                    PushPhiValues(ifb, trueTarget);
                    AppendLine($"if ({cond}) {{");
                    PushIndent();
                    
                    // Check if true target is a back-edge
                    if (visited.Contains(trueTarget))
                    {
                        AppendLine("// loop continue (true branch back-edge)");
                    }
                    else
                    {
                        InlineStructuredBlock(trueTarget, merge, postDom, visited, loopHeaders, resultVar);
                    }
                    
                    PopIndent();
                    AppendLine("} else {");
                    PushIndent();
                    
                    // Push phi values for false branch
                    PushPhiValues(ifb, falseTarget);
                    
                    // Restore visited state for false branch
                    visited.IntersectWith(visitedBeforeTrueBranch);
                    
                    // Check if false target is a back-edge
                    if (visited.Contains(falseTarget))
                    {
                        AppendLine("// loop continue (false branch back-edge)");
                    }
                    else
                    {
                        InlineStructuredBlock(falseTarget, merge, postDom, visited, loopHeaders, resultVar);
                    }
                    
                    PopIndent();
                    AppendLine("}");
                    
                    // Continue from merge point
                    if (merge != null && merge != stop)
                    {
                        InlineStructuredBlock(merge, stop, postDom, visited, loopHeaders, resultVar);
                    }
                }
            }
            else if (terminator is SwitchBranch sb)
            {
                var selector = Load(sb.Condition.Resolve());
                var merge = postDom.GetImmediateDominator(current);
                
                AppendLine($"switch (i32({selector})) {{");
                PushIndent();
                
                for (int i = 0; i < sb.NumCasesWithoutDefault; i++)
                {
                    AppendLine($"case {i}: {{");
                    PushIndent();
                    var caseTarget = sb.GetCaseTarget(i);
                    if (!visited.Contains(caseTarget))
                    {
                        InlineStructuredBlock(caseTarget, merge, postDom, visited, loopHeaders, resultVar);
                    }
                    PopIndent();
                    AppendLine("}");
                }
                
                AppendLine("default: {");
                PushIndent();
                if (!visited.Contains(sb.DefaultBlock))
                {
                    InlineStructuredBlock(sb.DefaultBlock, merge, postDom, visited, loopHeaders, resultVar);
                }
                PopIndent();
                AppendLine("}");
                
                PopIndent();
                AppendLine("}");
                
                if (isLoopHeader)
                {
                    PopIndent();
                    AppendLine("}");
                }
                
                if (merge != null && merge != stop)
                {
                    InlineStructuredBlock(merge, stop, postDom, visited, loopHeaders, resultVar);
                }
            }
            else if (terminator != null)
            {
                // Fallback
                GenerateCodeFor(terminator);
                if (isLoopHeader)
                {
                    PopIndent();
                    AppendLine("}");
                }
            }
        }

        /// <summary>
        /// Push phi values for a branch terminator (unconditional branch).
        /// Phi values in ILGPU represent SSA merge points — when branching to a block,
        /// we assign the branch's source values to the phi destination variables.
        /// </summary>
        private void PushPhiValues(UnconditionalBranch branch) =>
            PushPhiValues(branch.Target, branch.BasicBlock);

        /// <summary>
        /// Push phi values for a conditional branch (IfBranch) to a specific target block.
        /// </summary>
        private void PushPhiValues(IfBranch branch, BasicBlock targetBlock) =>
            PushPhiValues(targetBlock, branch.BasicBlock);

        public override void GenerateCode()
        {
            // CRITICAL: Set i64/f64 emulation flags BEFORE body generation.
            // GenerateCode() runs before GenerateHeader() (see CodeGeneratorBackend.Compile).
            // Without this, KernelUsesI64 is null during body generation, causing the
            // TypeGenerator to fall back to Backend.EnableI64Emulation (true),
            // emitting emu_i64 types and i64_from_i32 calls. But GenerateHeader() later
            // sets KernelUsesI64=false (if the kernel's own IR has no Int64) and omits the
            // emulation library — producing unresolved call targets in the WGSL.
            // Fix: scan kernel AND helper methods' IR here so body and header are consistent.
            SetEmulationFlags();

            // Shared arrays an atomic touches are atomic arrays: their loads and stores must know before the body.
            ScanForSharedAtomics();

            // Pre-scan for subgroup, broadcast, and barrier usage BEFORE SetupIndexVariables().
            // The range check (early return for excess threads) breaks WGSL static uniformity
            // analysis for kernels using subgroups or barriers, so we need these flags set first.
            ScanForSubgroupAndBroadcastUsage();

            var _kernelMethodName = Method.Handle.Name ?? "unknown";
            _isScanKernel = _kernelMethodName.Contains("MultiPassScan") || _kernelMethodName.Contains("SingleGroupScan")
                         || _kernelMethodName.Contains("RadixSort");

            string workgroupSize = GetWorkgroupSize();

            // --- BODY-FIRST GENERATION ---
            // We need to know if the body uses subgroup builtins BEFORE emitting the signature.
            // The IR pre-scan (_usesSubgroups) may miss inlined methods. Instead, generate the
            // body into a temporary StringBuilder, check if it references subgroup_size or
            // subgroup_invocation_id, then emit the correct function signature.

            // Save the current builder position so we can inject the signature before the body.
            int signatureInsertPosition = Builder.Length;

            // Emit a placeholder for the signature (we'll replace it after generating the body).
            // We use a unique sentinel that we'll replace with the real signature.
            const string signatureSentinel = "/*__WGSL_SIGNATURE_PLACEHOLDER__*/";
            Builder.AppendLine(signatureSentinel);

            PushIndent();

            // workgroup_size is a module-scope const — no runtime assignment needed.

            // 0. Pre-scan parameters to identify emulated 64-bit types
            // This MUST happen before hoisting so that Load/Store know which buffers are emulated
            PreScanEmulatedParameters();

            // 0b. Decide which read-only Float16 sub-word params can skip the atomic RMW machinery.
            // MUST run here: PreScanEmulatedParameters (above) has populated _subWordFloat16Params,
            // the constructor has populated coalesce/body-struct classification, and this is still
            // BEFORE body generation (so the load sites see the decision) and BEFORE GenerateHeader
            // (which emits the binding decl and runs after body gen). A packed sub-word f16 buffer
            // only needs array<atomic<u32>> because concurrent sub-word STORES race on the u32 word;
            // a param that is never written (a weight/activation input) has no such race, so plain
            // array<u32> + plain indexed load is value-identical and ~220x faster at conv/GEMM scale
            // (atomicLoad on a small shared weight buffer read by tens of millions of threads
            // serializes; measured 30,523ms -> 138ms on RTX 4070). Scoped to Float16 first and to
            // params that get their OWN direct binding (not coalesced, not a body-struct field, not
            // passed by pointer to a helper whose ptr param type would then mismatch).
            ScanForStoredSubWordParams();
            // 5.4.66: every sub-word type (byte, sbyte, short, ushort, Half, BFloat16, FP8, FP4, packed 4-bit), not only Float16:
            // a never-written byte view (a codec's source picture) paid an atomicLoad per word for nothing (Geordi, Codecs WebP).
            foreach (var swParamIdx in _subWordParams.Keys)
            {
                if (_paramPassedToHelper.Contains(swParamIdx)) continue;        // helper ptr type would mismatch
                if (_directParamCoalesceMembership.ContainsKey(swParamIdx)) continue; // shares a coalesced binding
                if (_bodyStructParams.ContainsKey(swParamIdx)) continue;        // body-struct field, not a direct binding
                if (_subWordBodyStructBindingNames.ContainsKey(swParamIdx)) continue; // synthetic body-struct field index
                // ever written: plain only when the caller promises word-exclusive writes ([ExclusiveWordWrites])
                if (_storedSubWordParams.Contains(swParamIdx) && (!HasExclusiveWordWrites(swParamIdx) || _atomicOpSubWordParams.Contains(swParamIdx))) continue;
                _plainSubWordParams.Add(swParamIdx);
            }

            // 0c. Views chosen at run time (select / phi of views) become offsets into their root view.
            ScanChosenViews();

            // 1. Scan and declare hoisted variables
            HoistCrossBlockVariables(Method.Blocks);

            // 2. Setup standard bindings
            SetupIndexVariables();
            SetupParameterBindings();

            // FIX: Set up kernel's own local allocations (e.g., Alloca for `out` parameters).
            // These are NOT handled by HoistCrossBlockVariables (skips pointers) and NOT
            // handled by the inlining code (which only sets up the HELPER's local allocations).
            // Without this, alloca-backed variables (like `v_22` for `out ScanBoundaries<T>`)
            // are used but never declared, causing WGSL compilation errors.
            SetupAllocations(Allocas.LocalAllocations, MemoryAddressSpace.Local);

            // 3. START CONTROL FLOW
            // Save position before code generation for post-processing
            int codeGenStartPosition = Builder.Length;

            if (Method.Blocks.Count == 1)
            {
                GenerateCodeInternal();
            }
            else if (HasIrreducibleLoop())
            {
                // Two or more entries into one cycle (a goto into a loop): the structured generator below assumes one
                // header per loop and dropped the blocks after such a region (BackendTestBase.ScfIrreducible: no code
                // after the loops, the result store never ran, every thread read 0). A state machine runs any graph.
                _useDeferredDeclarations = true;
                _deferredVarDeclarations.Clear();
                GenerateIrreducibleStateMachine();
                _useDeferredDeclarations = false;
                if (_deferredVarDeclarations.Count > 0)
                {
                    var deferred = string.Join(Environment.NewLine, _deferredVarDeclarations) + Environment.NewLine;
                    Builder.Insert(codeGenStartPosition, deferred);
                    codeGenStartPosition += deferred.Length;
                }
            }
            else if (_loops.Count == 0) // No Loops -> Acyclic
            {
                // Enable deferred declarations: in WGSL, 'var' inside if/else/loop is
                // block-scoped. Variables first encountered in one branch would be invisible
                // to sibling branches. Deferring declarations to function scope fixes this.
                _useDeferredDeclarations = true;
                _deferredVarDeclarations.Clear();
                var pd = global::ILGPU.IR.Analyses.Dominators.CreatePostDominators(Method.Blocks);
                GenerateStructuredCode(Method.EntryBlock, null, pd);
                _useDeferredDeclarations = false;
                // Insert deferred declarations at the start of code gen (function scope)
                if (_deferredVarDeclarations.Count > 0)
                {
                    var deferred = string.Join(Environment.NewLine, _deferredVarDeclarations) + Environment.NewLine;
                    Builder.Insert(codeGenStartPosition, deferred);
                    codeGenStartPosition += deferred.Length;
                }
            }
            else
            {
                // Enable deferred declarations (same rationale as acyclic path above)
                _useDeferredDeclarations = true;
                _deferredVarDeclarations.Clear();
                var pd = global::ILGPU.IR.Analyses.Dominators.CreatePostDominators(Method.Blocks);
                GenerateStructuredCode(Method.EntryBlock, null, pd);
                _useDeferredDeclarations = false;
                if (_deferredVarDeclarations.Count > 0)
                {
                    var deferred = string.Join(Environment.NewLine, _deferredVarDeclarations) + Environment.NewLine;
                    Builder.Insert(codeGenStartPosition, deferred);
                    codeGenStartPosition += deferred.Length;
                }
            }

            FixStructuredBodyScoping(codeGenStartPosition, Method.Blocks.Count > 1);

            // PHASE 4: Dead variable elimination.
            // Remove hoisted "var v_N : type;" pre-declarations that are never
            // referenced elsewhere in the function body. Hoisting pre-declares
            // variables for all cross-block values, but structured code generation
            // may eliminate the code paths that use some of them.
            // IMPORTANT: Only target "var v_" (hoisted pre-declarations). Never
            // remove "let v_" lines — those are active computations whose removal
            // can break binding layout detection and eliminate needed values.
            {
                string fullBody = Builder.ToString(signatureInsertPosition,
                    Builder.Length - signatureInsertPosition);
                var lines = fullBody.Split('\n');
                int removedCount = EliminateDeadVarDeclarations(lines);
#if DEAD_VAR_ELIM_CHECK
                {
                    var reference = fullBody.Split('\n');
                    int referenceRemoved = EliminateDeadVarDeclarationsReference(reference);
                    if (referenceRemoved != removedCount || !System.Linq.Enumerable.SequenceEqual(reference, lines))
                        throw new System.InvalidOperationException($"[DeadVarElim] token pass ({removedCount}) differs from the reference scan ({referenceRemoved}) in {_kernelMethodName}");
                }
#endif

                if (removedCount > 0)
                {
                    Builder.Remove(signatureInsertPosition, Builder.Length - signatureInsertPosition);
                    for (int li = 0; li < lines.Length; li++)
                    {
                        if (lines[li] != null)
                        {
                            if (li > 0 && Builder.Length > signatureInsertPosition)
                                Builder.Append('\n');
                            Builder.Append(lines[li]);
                        }
                    }
                    if (WebGPUBackend.VerboseLogging)
                        WebGPUBackend.Log($"[DeadVarElim] Removed {removedCount} unused declarations");
                }
            }

            // PHASE 5: single-assignment hoisted vars become lets at their assignment (Tint's module step costs vars x
            // branches; see ConvertSingleAssignmentVarsToLet).
            {
                var lines = Builder.ToString(signatureInsertPosition, Builder.Length - signatureInsertPosition).Split('\n');
                int converted = ConvertSingleAssignmentVarsToLet(lines);
                if (converted > 0)
                {
                    Builder.Remove(signatureInsertPosition, Builder.Length - signatureInsertPosition);
                    bool first = true;
                    foreach (var l in lines)
                    {
                        if (l == null) continue;
                        if (!first) Builder.Append('\n');
                        Builder.Append(l);
                        first = false;
                    }
                    if (WebGPUBackend.VerboseLogging)
                        WebGPUBackend.Log($"[VarToLet] {converted} single-assignment vars became lets");
                }
            }

            PopIndent();
            Builder.AppendLine("}"); // End Function

            // --- NOW BUILD THE REAL SIGNATURE ---
            // Check the generated body to see if it actually uses subgroup builtins.
            // This is more reliable than the IR pre-scan which may miss inlined methods.
            string bodyText = Builder.ToString(signatureInsertPosition + signatureSentinel.Length + Environment.NewLine.Length,
                Builder.Length - signatureInsertPosition - signatureSentinel.Length - Environment.NewLine.Length);
            bool bodyUsesSubgroups = Backend.HasSubgroups &&
                (bodyText.Contains("subgroup_size") || bodyText.Contains("subgroup_invocation_id") ||
                 bodyText.Contains("subgroupShuffle") || bodyText.Contains("subgroupAdd") ||
                 bodyText.Contains("subgroupBroadcastFirst") || bodyText.Contains("subgroup_id"));

            // Determine which subgroup builtins to include in the entry point signature.
            // @builtin(subgroup_id) requires 'chromium_experimental_subgroup_matrix' which
            // is NOT part of the standard 'subgroups' extension. We compute subgroup_id
            // from available builtins instead: local_invocation_index / subgroup_size.
            bool bodyNeedsSubgroups = bodyUsesSubgroups || _usesGroupReduce;

            // Marker (parsed by WebGPUCompiledKernel.UsesGridIdxZ) so the dispatch path knows whether the
            // Z dimension is FREE for an X-workgroup-overflow fold. A kernel that reads Grid.IdxZ owns Z, so
            // its X-overflow must NOT be folded into Z. A 2D kernel (Grid.IdxX/IdxY only) leaves Z free.
            string gridIdxZMarker = KernelUsesGridIdxZ() ? "// @uses_grid_idx_z\n" : "";
            // Rename entry point builtins to _ep_xxx to avoid clashing with module-scope var<private>
            string signature = gridIdxZMarker + $"@compute @workgroup_size({workgroupSize})\n" +
                "fn main(@builtin(global_invocation_id) _ep_global_id : vec3<u32>, " +
                "@builtin(local_invocation_id) _ep_local_id : vec3<u32>, " +
                "@builtin(workgroup_id) _ep_group_id : vec3<u32>, " +
                "@builtin(num_workgroups) _ep_num_workgroups : vec3<u32>, " +
                "@builtin(local_invocation_index) _ep_local_index : u32" +
                (bodyNeedsSubgroups ? ", @builtin(subgroup_invocation_id) subgroup_invocation_id : u32, @builtin(subgroup_size) subgroup_size : u32" : "") +
                ") {";

            string builtinCopies = "\n" +
                "    // All builtins use 'let' (not var<private>) for WGSL uniformity analysis.\n" +
                "    // 'let' preserves uniformity tracking from @builtin parameters.\n" +
                "    let global_id = _ep_global_id;\n" +
                "    let local_id = _ep_local_id;\n" +
                "    let group_id = _ep_group_id;\n" +
                "    let num_workgroups = _ep_num_workgroups;\n" +
                "    let local_index = _ep_local_index;\n" +
                "    // Seed the runtime-zero used by F32 special-value helpers from a\n" +
                "    // @builtin value so Tint's const-evaluator cannot fold it. Required\n" +
                "    // because `bitcast<f32>(const_u32_with_inf_bit_pattern)` is rejected\n" +
                "    // at shader creation. See WGSLEmulationLibrary.F32SpecialValueFunctions.\n" +
                "    _ilgpu_runtime_zero = local_id.x ^ local_id.x;\n" +
                // The opaque zero for function-scope array indices (WGSLCodeGenerator.FunctionArrayIndex): resolved in
                // WebGPUBackend.CreateKernel once GenerateHeader has assigned its _scalar_params slot, or removed.
                "    /*__ILGPU_OPAQUE_ZERO_INIT__*/\n" +
                // The loop guard of the helper functions (WGSLCodeGenerator.LoopEntryZero): resolved in CreateKernel too.
                "    /*__ILGPU_LOOP_ZERO_INIT__*/\n" +
                (bodyNeedsSubgroups ? "    let subgroup_id = _ep_local_index / subgroup_size;\n" : "") +
                // The uniformity transform's synthetic loop counters, at FUNCTION scope so every loop that assigns one
                // (in any nested or sibling block) sees the declaration.
                string.Concat(_declaredSyntheticCounters.OrderBy(n => n, StringComparer.Ordinal).Select(n => $"    var {n} : i32 = 0;\n"));

            // Replace the sentinel with the real signature + builtin copies
            string fullOutput = Builder.ToString(signatureInsertPosition, Builder.Length - signatureInsertPosition);
            string scalarParamLets = HoistScalarParamLoads(ref fullOutput);
            fullOutput = fullOutput.Replace(signatureSentinel, signature + builtinCopies + scalarParamLets);

            Builder.Remove(signatureInsertPosition, Builder.Length - signatureInsertPosition);
            Builder.Append(fullOutput);
            // after the entry point and after its scalar-slot hoist (the helpers read the slots themselves)
            AppendMonomorphizedHelpers();
            // NOTE: The enable subgroups placeholder is resolved in WebGPUBackend.CreateKernel()
            // because the header is written to the upstream builder, not this.Builder.

            // Diagnostic WGSL dump (enable when debugging specific kernels)
            // if (_kernelMethodName.Contains("SomeKernel"))
            // {
            //     var escaped = fullOutput.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\r", "").Replace("\n", "\\n");
            //     Console.WriteLine($"WGSL_DUMP[{_kernelMethodName}|loops={_loops.Count}]:{escaped}:END_WGSL_DUMP");
            // }
        }
        // "_scalar_params[N]" with a literal slot (the dynamic-index forms are left alone)
        [System.Text.RegularExpressions.GeneratedRegex(@"\b_scalar_params\[(\d+)\]")]
        private static partial System.Text.RegularExpressions.Regex ScalarParamLoadPattern();

        /// <summary>
        /// Replaces every literal-slot read of <c>_scalar_params[N]</c> in the kernel body by <c>_sp_N</c> and returns the
        /// <c>let _sp_N : u32 = _scalar_params[N];</c> lines that load each slot ONCE at kernel entry.
        /// </summary>
        /// <remarks>
        /// Every view access re-read its element offset (and every scalar parameter its value) from the storage buffer, in
        /// whatever block it sat. DXC merges those equal loads across blocks into a PHI OF RESOURCE HANDLES, which is invalid
        /// DXIL ("Resource handle should returned by createHandle"): the shader of a loop with breaks, a select between a view
        /// read and 0, and a later store failed pipeline creation with "DXC compile failed with error: E_FAIL"
        /// (SpawnDev.ILGPU.ML CenterCropPadImpl, WebGPUTests.Op_CenterCropPad_CopiesData, 2026-10-21; reproduced as
        /// DebugAssertRemoval_LoopWithBreak_CenterCropPad_CorrectOutput). Whether DXC does it depends on the surrounding
        /// code - removing the dead debug-assert chains is what exposed it - so the cure is the shape, not that kernel: the
        /// slots are loaded in the entry block only, where there is nothing to merge. The values are dispatch constants, so
        /// hoisting changes no result; it also drops the repeated loads from hot loops.
        /// </summary>
        private static string HoistScalarParamLoads(ref string body)
        {
            var slots = new SortedSet<int>();
            foreach (System.Text.RegularExpressions.Match m in ScalarParamLoadPattern().Matches(body))
                slots.Add(int.Parse(m.Groups[1].Value));
            if (slots.Count == 0)
                return "";
            body = ScalarParamLoadPattern().Replace(body, "_sp_$1");
            var lets = new StringBuilder();
            foreach (int slot in slots)
                lets.Append("    let _sp_").Append(slot).Append(" : u32 = _scalar_params[").Append(slot).Append("];\n");
            return lets.ToString();
        }

        /// <summary>
        /// The variable-scoping post-process of a generated body (from <paramref name="codeGenStartPosition"/> to the
        /// end of <see cref="WGSLCodeGenerator.Builder"/>): the kernel body, and a view helper emitted as a function
        /// (<see cref="EmitMonomorphizedHelper"/>) through the same structured walker.
        /// </summary>
        private void FixStructuredBodyScoping(int codeGenStartPosition, bool multiBlock)
        {
            // CRITICAL: Post-process to fix variable scoping issues.
            // HoistCrossBlockVariables() declares cross-block vars at function scope, but its
            // analysis may miss variables used by terminators in other blocks (e.g., CompareValue
            // used as IfBranch condition). Code generators also emit "let v_N = expr;" which creates
            // block-scoped bindings that shadow hoisted vars. Fix: unconditionally convert ALL
            // "let v_N = expr;" to assignments, and add missing var declarations at function scope.
            // Pointer references (&param, &temp_) must remain as 'let' since they're immutable bindings.
            if (multiBlock)
            {
                string generatedCode = Builder.ToString(codeGenStartPosition, Builder.Length - codeGenStartPosition);
                var missingDeclarations = new List<string>(); // var declarations to add
                var hoistedLetDeclarations = new List<string>(); // pointer-alias lets to hoist
                // Name -> WGSL type for resolving arithmetic operand types in the missing-decl path.
                // Seeded with the ALREADY-EMITTED `var v_N : type;` declarations (the hoisted
                // inlined-helper temps - these are inlining-generated, NOT kernel IR values, so they
                // are absent from valueVariables), then extended as we declare each missing-decl temp.
                // This lets a LATER temp's arithmetic inherit the type of an EARLIER hoisted OR
                // missing-decl operand (the inlined-helper temps chain: v_a = acc+bias (f32);
                // v_b = v_a * v_c (f32); ...). Without it, the 2nd+ link falls back to the i32 default.
                var missingDeclInferredTypes = new Dictionary<string, string>(System.StringComparer.Ordinal);
                foreach (System.Text.RegularExpressions.Match dm in
                    VarDeclPattern().Matches(generatedCode))
                {
                    missingDeclInferredTypes[dm.Groups[1].Value] = dm.Groups[2].Value;
                }
                // Every name bound as a pointer alias (`let v_N = &x;`) anywhere in the body. A later `let v_M = v_N;`
                // (a SubView of a view parameter, a plain alias of a view) copies a POINTER, which WGSL cannot assign to
                // a `var`, so it must stay a `let`. _viewPointerVarNames only knows the struct-field view pointers: the
                // view PARAMETER alias `let v_2487 = &param8;` was missed, so `let v_2491 = v_2487;` became an assignment
                // to a variable nothing declared - Tint: "unresolved value 'v_2491'" (SpawnDev.Codecs
                // Av1CoefRoundTripKernel, which passes encDecInfo.SubView(2, 1); the SubView registers its target in
                // declaredVariables, so the missing-declaration step below never adds a `var` either).
                // simple = `&identifier` (hoistable to function scope); blockLocal = `&identifier[index]` etc. (depends
                // on block-local values, stays in its block, and so must anything that copies it).
                var simplePtrAliases = new HashSet<string>(_viewPointerVarNames, System.StringComparer.Ordinal);
                var blockLocalPtrAliases = new HashSet<string>(System.StringComparer.Ordinal);
                // The scan covers everything emitted so far, not just the body after codeGenStartPosition: the view
                // parameter aliases (`let v_2487 = &param8;`) are emitted ahead of it.
                foreach (System.Text.RegularExpressions.Match pm in PointerLetPattern().Matches(Builder.ToString()))
                {
                    if (IsAmpersandWordChars(pm.Groups[2].Value.Trim()))
                        simplePtrAliases.Add(pm.Groups[1].Value);
                    else
                        blockLocalPtrAliases.Add(pm.Groups[1].Value);
                }
                // Names that already have a `var v_N : type` declaration in the text, and the subset that are local
                // arrays. A SubView of a LOCAL array (`view.SubView(...)` on a LocalMemory/stackalloc view) registers its
                // target in declaredVariables but has no declaration; see the safety net below.
                var declaredByText = new HashSet<string>(System.StringComparer.Ordinal);
                var localArrayVars = new HashSet<string>(System.StringComparer.Ordinal);
                foreach (System.Text.RegularExpressions.Match vm in VarDeclAnyPattern().Matches(Builder.ToString()))
                {
                    declaredByText.Add(vm.Groups[1].Value);
                    if (vm.Groups[2].Success)
                        localArrayVars.Add(vm.Groups[1].Value);
                }
                bool anyReplacements = false;
                string processed = s_inlineLetPattern.Replace(generatedCode, match =>
                {
                    string indent = match.Groups[1].Value;
                    string varName = match.Groups[2].Value;
                    string expr = match.Groups[3].Value;

                    // A copy of a pointer into block-local state must stay where its source is.
                    if (blockLocalPtrAliases.Contains(expr.Trim()))
                    {
                        blockLocalPtrAliases.Add(varName);
                        return match.Value;
                    }

                    // Pointer aliases (expressions starting with '&') can't be declared as 'var'
                    // in WGSL — they must remain as 'let'. But 'let' has block scope, so if they're
                    // inside a case block and used from other case blocks, we must hoist them to
                    // function scope. ONLY hoist simple pointer aliases like &v_67 (references to
                    // module-scope shared memory). DO NOT hoist indexed expressions like &v_66[v_82]
                    // since those depend on block-local variables.
                    if (expr.TrimStart().StartsWith("&") || simplePtrAliases.Contains(expr.Trim()))
                    {
                        var trimmed = expr.TrimStart();
                        if (simplePtrAliases.Contains(expr.Trim()))
                        {
                            // The RHS is a pointer alias variable (e.g. v_27_f0, which is 'let v_27_f0 = &param1_f0;').
                            // WGSL cannot assign pointers to 'var' variables — keep as 'let' and hoist to function scope.
                            hoistedLetDeclarations.Add($"    let {varName} = {trimmed};");
                            _viewPointerVarNames.Add(varName); // Also track v_28 as a pointer alias
                            simplePtrAliases.Add(varName);
                            anyReplacements = true;
                            return ""; // Remove from case block; will be emitted at function scope
                        }
                        // Simple pointer alias: &identifier (no brackets, no dots, no operators)
                        // e.g. &v_67, &param0 — these reference module-scope or function-scope vars
                        bool isSimpleRef = IsAmpersandWordChars(trimmed);
                        if (isSimpleRef)
                        {
                            hoistedLetDeclarations.Add($"    let {varName} = {trimmed};");
                            anyReplacements = true;
                            return ""; // Remove from case block; will be emitted at function scope
                        }
                        // Complex pointer expression (e.g. &v_66[v_82]) — keep as-is in block
                        return match.Value;
                    }

                    // Safety net: a name registered in declaredVariables WITHOUT a declaration anywhere in the text
                    // (GenerateCode(SubViewValue) registers its target and emits only a `let`). Turning that `let` into an
                    // assignment leaves the name undeclared - Tint: "unresolved value" (SpawnDev.Codecs
                    // Vp9FrameSequentialEncodeKernel.EncodeWavefrontBatchKernel: SubView of a local array). The source is
                    // a function-scope local array, so the alias is its address; hoisted like the other pointer aliases.
                    if (declaredVariables.Contains(varName) && !declaredByText.Contains(varName)
                        && localArrayVars.Contains(expr.Trim()))
                    {
                        hoistedLetDeclarations.Add($"    let {varName} = &{expr.Trim()};");
                        _viewPointerVarNames.Add(varName);
                        simplePtrAliases.Add(varName);
                        anyReplacements = true;
                        return ""; // Remove from case block; will be emitted at function scope
                    }

                    anyReplacements = true;

                    // If this variable wasn't already declared by HoistCrossBlockVariables,
                    // we need to add a var declaration at function scope
                    if (!declaredVariables.Contains(varName))
                    {
                        // Infer type from expression patterns
                        string inferredType = InferWgslType(expr);

                        // Try valueVariables lookup for more accurate type
                        foreach (var kvp in valueVariables)
                        {
                            if (kvp.Value.Name == varName)
                            {
                                inferredType = kvp.Value.Type;
                                break;
                            }
                        }

                        // RHS-lookup fallback: when `expr` is a bare identifier naming
                        // another tracked variable, inherit THAT variable's type instead
                        // of guessing from expression shape. This fixes the case where
                        // `let v_X = v_alloca;` aliases a LocalMemory `array<T, N>` alloca
                        // through a ViewType IR value. TypeGenerator maps ViewType to its
                        // element type (i32), which is wrong for `var` declarations that
                        // will then be indexed via `&v_X[i]`. Propagating the underlying
                        // alloca's array type preserves indexability. Without this, the
                        // subsequent `*&v_X[i] = ...;` stores write into a scalar and get
                        // silently discarded (Tuvok's 2026-04-24 VP9 iDCT 8x8 report).
                        var exprTrimmed = expr.Trim();
                        if (IsSimpleIdentifier(exprTrimmed))
                        {
                            foreach (var kvp in valueVariables)
                            {
                                if (kvp.Value.Name == exprTrimmed)
                                {
                                    inferredType = kvp.Value.Type;
                                    break;
                                }
                            }
                        }

                        // Binary-arithmetic operand-type lookup: InferWgslType defaults
                        // arithmetic (A + B, A * B, ...) to i32 from expression SHAPE alone,
                        // which is wrong for float/u32 operands. WGSL requires both operands of
                        // an arithmetic op to share the result type, so inherit the type of a
                        // tracked non-i32 operand. Fixes inlined-helper temps like FusedActivate's
                        // `v = acc + bias` (f32+f32) being declared i32 and rejected by Tint
                        // ("cannot assign f32 to i32"). Bug #3 (FusedRegBlockedLinearActivation),
                        // 2026-06-09.
                        if (inferredType == "i32"
                            && TryInferArithmeticOperandType(exprTrimmed, missingDeclInferredTypes, out var arithOperandType))
                        {
                            inferredType = arithOperandType;
                        }
                        // Record this temp's resolved type so a later missing-decl temp that does
                        // arithmetic on it (the inlined-helper chain) can inherit it.
                        missingDeclInferredTypes[varName] = inferredType;

                        // WGSL: pointer types are not constructible and can't be declared
                        // as 'var'. They will be bound as 'let' at their point of use.
                        if (!inferredType.StartsWith("ptr<"))
                        {
                            if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[DIAG-MISSING-DECL] Adding var {varName} : {inferredType}");
                            missingDeclarations.Add($"    var {varName} : {inferredType};");
                        }
                        else
                        {
                            if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[DIAG-MISSING-SKIP] Skipping ptr var {varName} : {inferredType}");
                        }
                        declaredVariables.Add(varName);
                    }

                    // Convert "let v_N = expr;" to "v_N = expr;" (assignment only)
                    return $"{indent}{varName} = {expr};";
                });

                if (anyReplacements)
                {
                    Builder.Remove(codeGenStartPosition, Builder.Length - codeGenStartPosition);

                    // Insert missing var declarations at the function scope (before generated code)
                    if (missingDeclarations.Count > 0)
                    {
                        foreach (var decl in missingDeclarations)
                            Builder.AppendLine(decl);
                    }

                    // Insert hoisted pointer-alias let declarations at function scope - ONCE per name. The
                    // structured emitter can emit the same IR value's code in two branches (legal while each copy
                    // was block-scoped); lifted to function scope, the second copy was a redeclaration:
                    // "redeclaration of 'v_421'" (SpawnScene GpuBundleAdjuster.PointSolveKernel, 2026-09-28; test
                    // BackendTestBase.PointerAlias_ViewStoredInTwoBranches_DeclaredOnce). A name bound to two
                    // DIFFERENT expressions would be a real codegen conflict: fail loud, never emit it.
                    if (hoistedLetDeclarations.Count > 0)
                    {
                        var hoistedByName = new Dictionary<string, string>(System.StringComparer.Ordinal);
                        foreach (var decl in hoistedLetDeclarations)
                        {
                            var m = LetNamePattern().Match(decl);
                            string name = m.Success ? m.Groups[1].Value : decl;
                            if (hoistedByName.TryGetValue(name, out var previous))
                            {
                                if (previous.Trim() != decl.Trim())
                                    throw new InvalidOperationException(
                                        $"WGSL codegen: pointer alias '{name}' bound twice with different expressions: '{previous.Trim()}' and '{decl.Trim()}'");
                                continue;
                            }
                            hoistedByName[name] = decl;
                            Builder.AppendLine(decl);
                        }
                    }

                    Builder.Append(processed);
                }

                // Note: Barrier extraction post-processing is no longer needed.
                // With structured loop generation, barriers are emitted directly
                // in the loop body at the correct scope, ensuring uniform control flow.

            }

            // PHASE 3: Hoist ALL 'var v_N' declarations to function scope.
            //
            // WGSL block-scopes 'var' declarations: a variable declared inside an
            // if/else/loop body is invisible to sibling scopes. The structured code
            // generator can emit the same IR block in multiple WGSL scopes (via
            // UnvisitSharedTargets), and separate IR PrimitiveValue nodes for the
            // same constant get the same variable name via Load() caching. This
            // causes "unresolved value" errors when one scope's 'var' is referenced
            // from a sibling scope.
            //
            // Fix: unconditionally move every 'var v_N' declaration to function
            // scope. Only v_N-prefixed variables are touched — local arrays, structs,
            // and other naming conventions are left in place.
            if (multiBlock)
            {
                string code = Builder.ToString(codeGenStartPosition, Builder.Length - codeGenStartPosition);

                var hoistedVars = new Dictionary<string, string>();

                string hoisted = s_varHoistPattern.Replace(code, match =>
                {
                    string indent = match.Groups[1].Value;
                    string varName = match.Groups[2].Value;
                    string varType = match.Groups[3].Value.Trim();
                    bool hasInit = match.Groups[4].Success && match.Groups[4].Value.Length > 0;
                    string initExpr = hasInit ? match.Groups[4].Value : null;

                    if (!hoistedVars.ContainsKey(varName))
                        hoistedVars[varName] = varType;

                    if (hasInit)
                        return $"{indent}{varName} = {initExpr};";

                    return "";
                });

                // Bug #3 fixpoint: a temp declared `i32` but assigned binary ARITHMETIC whose
                // operand is non-i32 must take the operand's type (WGSL requires both arithmetic
                // operands to share the result type). The string-heuristic that typed missing-decl
                // temps can't see operand types across the inlined-helper f32 chain (acc+bias ->
                // v_b = v_a * v_c -> ...). Here the COMPLETE name->type map exists, so resolve to a
                // fixpoint over the assignments. Monotonic (i32 -> non-i32 only) => terminates.
                {
                    // COMPLETE operand-type map: hoistedVars (the code-window decls just scanned)
                    // PLUS the HoistCrossBlockVariables declarations emitted BEFORE
                    // codeGenStartPosition (absent from `code`, hence absent from hoistedVars - this
                    // is exactly why the f32 operand v_10015 was invisible). Corrections update both
                    // maps so the chain resolves in any order.
                    var allKnownTypes = new Dictionary<string, string>(hoistedVars, System.StringComparer.Ordinal);
                    foreach (System.Text.RegularExpressions.Match pm in
                        s_varHoistPattern.Matches(Builder.ToString(0, codeGenStartPosition)))
                    {
                        allKnownTypes[pm.Groups[2].Value] = pm.Groups[3].Value.Trim();
                    }
                    var s_assignRe = AssignPattern();
                    var arithOps = new[] { " + ", " - ", " * ", " / ", " % " };
                    bool changed = true;
                    while (changed)
                    {
                        changed = false;
                        foreach (System.Text.RegularExpressions.Match am in s_assignRe.Matches(hoisted))
                        {
                            var lhs = am.Groups[1].Value;
                            if (!hoistedVars.TryGetValue(lhs, out var lhsType) || lhsType != "i32")
                                continue;
                            var rhs = am.Groups[2].Value;
                            if (rhs.Contains("==") || rhs.Contains("i32(")) continue;
                            if (!(rhs.Contains(" + ") || rhs.Contains(" - ") || rhs.Contains(" * ")
                                  || rhs.Contains(" / ") || rhs.Contains(" % ")))
                                continue;
                            foreach (var op in rhs.Split(arithOps, System.StringSplitOptions.RemoveEmptyEntries))
                            {
                                var tok = op.Trim().Trim('(', ')').Trim();
                                if (allKnownTypes.TryGetValue(tok, out var ot)
                                    && ot != "i32" && ot != "bool" && !ot.StartsWith("ptr<"))
                                {
                                    hoistedVars[lhs] = ot;
                                    allKnownTypes[lhs] = ot;
                                    changed = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                if (hoistedVars.Count > 0)
                {
                    Builder.Remove(codeGenStartPosition, Builder.Length - codeGenStartPosition);
                    foreach (var kvp in hoistedVars)
                        Builder.AppendLine($"    var {kvp.Key} : {kvp.Value};");
                    Builder.Append(hoisted);
                }
            }
        }

        private string GetPrefix(Value value)
        {
            // If the variable was hoisted to the top of main(), it's already a 'var'
            // and we must use a direct assignment (no prefix).
            // Otherwise, we use 'let ' to declare it locally.
            return _hoistedPrimitives.Contains(value) ? "" : "let ";
        }

        /// <summary>
        /// PHASE 4 of <see cref="GenerateCode()"/>: removes hoisted "var v_N : type;" declaration lines whose variable no
        /// other (remaining) line mentions as a whole word. Lines are scanned in order and a removed line no longer counts
        /// as a reference for the lines after it. Returns the number removed; removed lines become null.
        /// </summary>
        /// <remarks>
        /// One tokenizing pass + a per-identifier count of the lines that mention it. The previous form searched every
        /// line for every declaration (O(declarations x body)): MEASURED 2026-10-04 in a cold Anaglyphohol start (DAv3,
        /// AOT, CPU profile) it was ~150-250 ms of the 937 ms the page spent compiling kernels.
        /// </remarks>
        private static int EliminateDeadVarDeclarations(string[] lines)
        {
            // identifiers of each line (distinct), and how many lines mention each identifier
            var lineWords = new HashSet<string>[lines.Length];
            var linesMentioning = new Dictionary<string, int>(StringComparer.Ordinal);
            for (int li = 0; li < lines.Length; li++)
            {
                var line = lines[li];
                if (line == null) continue;
                HashSet<string> words = null;
                int i = 0;
                while (i < line.Length)
                {
                    if (!IsWordChar(line[i])) { i++; continue; }
                    int start = i;
                    while (i < line.Length && IsWordChar(line[i])) i++;
                    var word = line.Substring(start, i - start);
                    words ??= new HashSet<string>(StringComparer.Ordinal);
                    if (words.Add(word))
                        linesMentioning[word] = linesMentioning.TryGetValue(word, out int c) ? c + 1 : 1;
                }
                lineWords[li] = words;
            }

            int removedCount = 0;
            for (int li = 0; li < lines.Length; li++)
            {
                string varName = DeadVarCandidate(lines[li]);
                if (varName == null) continue;
                bool referenced;
                if (IsWordOnly(varName))
                {
                    // mentioned by a line other than this declaration (which mentions it as a whole word itself)
                    linesMentioning.TryGetValue(varName, out int mentions);
                    bool selfMentions = lineWords[li] != null && lineWords[li].Contains(varName);
                    referenced = mentions - (selfMentions ? 1 : 0) > 0;
                }
                else
                {
                    // a name with a non-word character is never one token: fall back to the substring scan
                    referenced = false;
                    for (int lj = 0; lj < lines.Length && !referenced; lj++)
                        if (lj != li && lines[lj] != null && ContainsWordBoundary(lines[lj], varName)) referenced = true;
                }
                if (referenced) continue;
                lines[li] = null;
                removedCount++;
                if (lineWords[li] != null)
                    foreach (var word in lineWords[li]) linesMentioning[word]--;
            }
            return removedCount;
        }

        /// <summary>
        /// PHASE 5 of <see cref="GenerateCode()"/>: turns every hoisted <c>var v_N : T;</c> that is assigned once per scope,
        /// and read only after that assignment in the same block or a block inside it, into <c>let v_N : T = expr;</c> at
        /// each assignment, and drops the declaration. Returns the number of names converted; dropped lines become null.
        /// </summary>
        /// <remarks>
        /// Tint's module step (WGSL resolve + uniformity analysis) costs about (function-scope vars in scope) x (branches
        /// and loops) in time AND memory, and nothing for a <c>let</c>. Hoisting every value to a function-scope var made
        /// the big SpawnDev.Codecs kernels unloadable: MEASURED 2026-10-26 in Chrome 156, the GPU process of
        /// Vp8KeyframeDecodeStepKernel (66k lines, 23k vars, 2.4k branches) grew 600 MB/s to 16 GB while creating the shader
        /// module and was killed ("A valid external Instance reference no longer exists"); with the single-assignment vars
        /// as lets (87% of them) the module step takes 2.9 s, and Av1EncodeFrameStepKernel's 17.8 s -> 0.8 s. Synthetic,
        /// 4000 values / 2000 branches: hoisted vars 991 ms / 923 MB, lets 83 ms / 198 MB.
        /// One IR block emitted in several sibling scopes assigns the same name once in each: every copy becomes a let of
        /// its own. A name stays a var when one assignment's block contains another's (phi copies, a reassignment), a read
        /// is not preceded by exactly one assignment whose block contains it (a read after a merge, a zero-initialized
        /// read, a value carried from an earlier loop iteration, a read in a sibling scope), it is written through a
        /// member, index or compound assignment, or its address is taken. The generator writes one statement per line; a
        /// comment's text is not scanned.
        /// </remarks>
        private static int ConvertSingleAssignmentVarsToLet(string[] lines)
        {
            // innermost brace block of each line (the block a statement starting on that line belongs to)
            var blockParent = new List<int> { -1 };
            var blockOfLine = new int[lines.Length];
            int current = 0;
            var info = new Dictionary<string, LetCandidate>(StringComparer.Ordinal);
            LetCandidate Get(string name)
            {
                if (!info.TryGetValue(name, out var c))
                {
                    c = new LetCandidate();
                    info[name] = c;
                }
                return c;
            }
            for (int li = 0; li < lines.Length; li++)
            {
                blockOfLine[li] = current;
                var line = lines[li];
                if (line == null) continue;
                int comment = line.IndexOf("//", StringComparison.Ordinal);
                int end = comment >= 0 ? comment : line.Length;
                var decl = s_varHoistPattern.Match(line);
                string declared = null;
                if (decl.Success)
                {
                    declared = decl.Groups[2].Value;
                    var c = Get(declared);
                    c.Declarations++;
                    c.DeclLine = li;
                    c.DeclType = decl.Groups[3].Value.Trim();
                    // an initializer naming another value is a real computation, not the hoisted zero
                    if (decl.Groups[4].Success && decl.Groups[4].Value.Contains("v_", StringComparison.Ordinal))
                        c.Disqualified = true;
                }
                int i = 0;
                while (i < end)
                {
                    char ch = line[i];
                    if (ch == '{') { blockParent.Add(current); current = blockParent.Count - 1; i++; continue; }
                    if (ch == '}') { if (current > 0) current = blockParent[current]; i++; continue; }
                    if (!IsWordChar(ch)) { i++; continue; }
                    int start = i;
                    while (i < end && IsWordChar(line[i])) i++;
                    if (i - start < 3 || line[start] != 'v' || line[start + 1] != '_' || !char.IsDigit(line[start + 2]))
                        continue;
                    if (start > 0 && IsWordChar(line[start - 1]))
                        continue;
                    var name = line.Substring(start, i - start);
                    if (name == declared) continue; // the declaration itself
                    var cand = Get(name);
                    // what precedes / follows the token (spaces skipped)
                    int before = start - 1;
                    while (before >= 0 && line[before] == ' ') before--;
                    bool statementStart = before < 0 || line[before] == '{' || line[before] == ';';
                    int after = i;
                    while (after < end && line[after] == ' ') after++;
                    char next = after < end ? line[after] : '\0';
                    char next2 = after + 1 < end ? line[after + 1] : '\0';
                    // address-of: `&v_N` with the `&` against the name and no operand before it (`a & v_N` is a bitwise and)
                    if (start > 0 && line[start - 1] == '&' &&
                        (start < 2 || !(IsWordChar(line[start - 2]) || line[start - 2] == ')' || line[start - 2] == ']')))
                    {
                        cand.Disqualified = true;
                        continue;
                    }
                    if (statementStart && (next == '.' || next == '['))
                    {
                        cand.Disqualified = true; // member / element write (or a statement we do not model)
                        continue;
                    }
                    if ((next == '+' || next == '-') && next2 == next) { cand.Disqualified = true; continue; }
                    if (next2 == '=' && "+-*/%&|^".IndexOf(next) >= 0) { cand.Disqualified = true; continue; }
                    char next3 = after + 2 < end ? line[after + 2] : '\0';
                    if ((next == '<' || next == '>') && next2 == next && next3 == '=') { cand.Disqualified = true; continue; } // <<= >>=
                    if (statementStart && next == '=' && next2 != '=')
                    {
                        cand.AssignLines ??= new List<int>();
                        cand.AssignLines.Add(li);
                        // only `v_N = expr;` alone on its line can become `let v_N : T = expr;`
                        if (before >= 0) cand.Disqualified = true;
                        continue;
                    }
                    cand.Uses ??= new List<int>();
                    cand.Uses.Add(li);
                }
            }

            // is block `inner` the block `outer` or nested inside it
            bool Within(int inner, int outer)
            {
                while (inner != outer && inner > 0) inner = blockParent[inner];
                return inner == outer;
            }
            int converted = 0;
            foreach (var kv in info)
            {
                var c = kv.Value;
                var defs = c.AssignLines;
                if (c.Disqualified || c.Declarations != 1 || defs == null || defs.Count > MaxLetCopies) continue;
                // Several assignments are fine when each sits in its own scope - the same IR block emitted in sibling
                // scopes (12,941 of Vp8EntropyStepKernel's 16k remaining vars) - and is then a let of its own: no
                // assignment's block may contain another's (that would be a reassignment), ...
                bool ok = true;
                for (int i = 0; i < defs.Count && ok; i++)
                    for (int j = 0; j < defs.Count && ok; j++)
                        if (i != j && Within(blockOfLine[defs[j]], blockOfLine[defs[i]])) ok = false;
                // ... and every read comes after exactly one assignment whose block contains it (a read after a merge
                // of several assignments, like a phi, keeps the var)
                if (ok && c.Uses != null)
                {
                    foreach (int use in c.Uses)
                    {
                        int covering = 0;
                        foreach (int def in defs)
                            if (def < use && Within(blockOfLine[use], blockOfLine[def])) covering++;
                        if (covering != 1) { ok = false; break; }
                    }
                }
                if (!ok) continue;
                foreach (int def in defs)
                {
                    var line = lines[def];
                    int nameAt = line.IndexOf(kv.Key, StringComparison.Ordinal);
                    int eq = line.IndexOf('=', nameAt + kv.Key.Length);
                    lines[def] = line.Substring(0, nameAt) + "let " + kv.Key + " : " + c.DeclType + " =" + line.Substring(eq + 1);
                }
                lines[c.DeclLine] = null;
                converted++;
            }
            return converted;
        }

        /// <summary>The most sibling-scope copies of one value <see cref="ConvertSingleAssignmentVarsToLet"/> checks.</summary>
        private const int MaxLetCopies = 16;

        private sealed class LetCandidate
        {
            public int Declarations, DeclLine = -1;
            public string DeclType;
            public bool Disqualified;
            public List<int> AssignLines, Uses;
        }

        /// <summary>The variable a "var v_N :" / "var v_N_suffix :" declaration line declares, else null.</summary>
        private static string DeadVarCandidate(string line)
        {
            if (line == null) return null;
            var trimmed = line.TrimStart();
            if (!trimmed.StartsWith("var v_")) return null;
            int nameEnd = trimmed.IndexOfAny(s_varNameEnd, 4);
            return nameEnd > 4 ? trimmed.Substring(4, nameEnd - 4) : null;
        }
        private static readonly char[] s_varNameEnd = { ' ', ':' };

        private static bool IsWordOnly(string s)
        {
            foreach (var c in s) if (!IsWordChar(c)) return false;
            return s.Length > 0;
        }

#if DEAD_VAR_ELIM_CHECK
        /// <summary>The original O(declarations x body) scan, kept only to check <see cref="EliminateDeadVarDeclarations"/>.</summary>
        private static int EliminateDeadVarDeclarationsReference(string[] lines)
        {
            int removedCount = 0;
            for (int li = 0; li < lines.Length; li++)
            {
                string varName = DeadVarCandidate(lines[li]);
                if (varName == null) continue;
                bool referenced = false;
                for (int lj = 0; lj < lines.Length; lj++)
                {
                    if (lj == li || lines[lj] == null) continue;
                    if (ContainsWordBoundary(lines[lj], varName)) { referenced = true; break; }
                }
                if (!referenced) { lines[li] = null; removedCount++; }
            }
            return removedCount;
        }
#endif

        /// <summary>
        /// Checks if <paramref name="text"/> contains <paramref name="word"/> as a
        /// whole word (surrounded by non-word characters or string boundaries).
        /// Used by dead variable elimination to avoid false positives like v_1 matching v_10.
        /// </summary>
        private static bool ContainsWordBoundary(string text, string word)
        {
            int pos = 0;
            while (pos <= text.Length - word.Length)
            {
                int idx = text.IndexOf(word, pos, StringComparison.Ordinal);
                if (idx < 0) return false;

                bool startOk = idx == 0 || !IsWordChar(text[idx - 1]);
                bool endOk = idx + word.Length >= text.Length || !IsWordChar(text[idx + word.Length]);
                if (startOk && endOk) return true;

                pos = idx + 1;
            }
            return false;
        }

        private static bool IsWordChar(char c) => char.IsLetterOrDigit(c) || c == '_';

        // FixGridStrideLoopUniformity — DELETED (Phase 0.4)
        // The regex-based post-processing pass has been replaced by direct
        // uniform break emission in GenerateLoopConstruct() with proper
        // tile loop vs grid-stride loop classification.
        // See: ClassifyLoopType(), TryRemoveGroupIndex(), FindPhiInitValue()


        /// <summary>
        /// Infers the WGSL type from an expression string for post-processing var declarations.
        /// </summary>
        /// <summary>
        /// True when <paramref name="s"/> looks like a bare WGSL identifier (ASCII
        /// letters, digits, underscore; must start with letter or underscore). Used by
        /// the post-codegen missing-declaration pass to decide when to look up the
        /// RHS of `let v_X = expr;` in valueVariables to inherit its type (instead of
        /// heuristically inferring from expression shape).
        /// </summary>
        private static bool IsSimpleIdentifier(string s)
        {
            if (string.IsNullOrEmpty(s)) return false;
            char first = s[0];
            if (!char.IsLetter(first) && first != '_') return false;
            for (int i = 1; i < s.Length; i++)
            {
                char c = s[i];
                if (!char.IsLetterOrDigit(c) && c != '_') return false;
            }
            return true;
        }

        /// <summary>
        /// For a binary ARITHMETIC expression (<c>A + B</c>, <c>A * B</c>, ...) in the
        /// missing-declaration fallback, returns the WGSL result type by inheriting the type
        /// of the first tracked operand variable that isn't the <c>i32</c> default. WGSL
        /// requires both operands of an arithmetic op to share the result type, so any tracked
        /// operand's type IS the result type. Used to override <see cref="InferWgslType"/>'s
        /// shape-only <c>i32</c> guess for float/u32 arithmetic (e.g. FusedActivate's
        /// <c>v = acc + bias</c>). Returns false when no non-i32 operand can be resolved.
        /// </summary>
        private bool TryInferArithmeticOperandType(
            string expr, Dictionary<string, string> localTypes, out string type)
        {
            type = "i32";
            if (!(expr.Contains(" + ") || expr.Contains(" - ") || expr.Contains(" * ")
                || expr.Contains(" / ") || expr.Contains(" % ")))
                return false;
            var operands = expr.Split(
                new[] { " + ", " - ", " * ", " / ", " % " },
                System.StringSplitOptions.RemoveEmptyEntries);
            foreach (var raw in operands)
            {
                var tok = raw.Trim().Trim('(', ')').Trim();
                if (!IsSimpleIdentifier(tok)) continue;
                // Earlier missing-decl temp in the same inlined-helper chain (e.g. the f32 acc+bias
                // temp feeding `v_b = v_a * v_c`). Checked first so the chain resolves in source order.
                if (localTypes != null && localTypes.TryGetValue(tok, out var lt) && lt != "i32")
                {
                    type = lt;
                    return true;
                }
                foreach (var kvp in valueVariables)
                {
                    if (kvp.Value.Name == tok)
                    {
                        if (kvp.Value.Type != "i32")
                        {
                            type = kvp.Value.Type;
                            return true;
                        }
                        break;
                    }
                }
            }
            return false;
        }

        private static string InferWgslType(string expr)
        {
            // Comparison operators and emulated comparison functions produce bool
            if (expr.Contains("f64_lt") || expr.Contains("f64_le") || expr.Contains("f64_gt") ||
                expr.Contains("f64_ge") || expr.Contains("f64_eq") || expr.Contains("f64_ne") ||
                expr.Contains("i64_lt") || expr.Contains("i64_le") || expr.Contains("i64_gt") ||
                expr.Contains("i64_ge") || expr.Contains("i64_eq") || expr.Contains("i64_ne") ||
                expr.Contains("u64_lt") || expr.Contains("u64_le") || expr.Contains("u64_gt") ||
                expr.Contains("u64_ge"))
                return "bool";
            // Comparison operators produce bool
            if (expr.Contains(" != ") || expr.Contains(" == ") || expr.Contains(" >= ") ||
                expr.Contains(" <= ") || expr.Contains(" > ") || expr.Contains(" < "))
                return "bool";
            // Bitwise ops: result type depends on operand types.
            // If wrapped in select() (from emit-site bool→i32 conversion), result is i32.
            // Otherwise, in MISSING-DECL path (inlined helpers), bool & bool is more common
            // than integer bitwise AND (which is handled by IR-aware hoisting path).
            if (expr.Contains(" | ") || expr.Contains(" & ") || expr.Contains(" ^ "))
            {
                if (expr.Contains("select("))
                    return "i32";
                return "bool";
            }
            // Arithmetic operators return integers
            if (expr.Contains(" * ") || expr.Contains(" / ") || expr.Contains(" % ") ||
                expr.Contains(" + ") || expr.Contains(" - "))
                return "i32";
            // emu_f64 emulation functions return vec2<f32>
            if (expr.Contains("f64_from_f32") || expr.Contains("f64_add") || expr.Contains("f64_sub") ||
                expr.Contains("f64_mul") || expr.Contains("f64_div") || expr.Contains("f64_neg") ||
                expr.Contains("f64_from_ieee754") || expr.Contains("emu_f64(") ||
                expr.Contains("f64_abs") || expr.Contains("f64_min") || expr.Contains("f64_max"))
                return "vec2<f32>";
            // emu_i64 emulation functions return vec2<u32>
            if (expr.Contains("i64_from_i32") || expr.Contains("u64_from_u32") ||
                expr.Contains("i64_add") || expr.Contains("i64_sub") || expr.Contains("i64_mul") ||
                expr.Contains("u64_mul") || expr.Contains("i64_neg") || expr.Contains("i64_abs") ||
                expr.Contains("i64_div") || expr.Contains("i64_rem") || expr.Contains("u64_div") || expr.Contains("u64_rem") ||
                expr.Contains("i64_and") || expr.Contains("i64_or") || expr.Contains("i64_xor") ||
                expr.Contains("i64_shl") || expr.Contains("i64_shr") || expr.Contains("u64_shr") ||
                expr.Contains("i64_not") || expr.Contains("emu_i64(") || expr.Contains("emu_u64("))
                return "vec2<u32>";
            // Extraction functions return scalars
            if (expr.Contains("f64_to_f32") || expr.Contains("f32("))
                return "f32";
            if (expr.Contains("i64_to_i32"))
                return "i32";
            if (expr.Contains("u64_to_u32"))
                return "u32";
            if (expr.Contains("i32("))
                return "i32";
            if (expr.Contains("u32("))
                return "u32";
            // Default to i32 (most common for unlisted arithmetic patterns)
            return "i32";
        }

        private string GetWorkgroupSize()
        {
            // If the kernel was compiled with a specific MaxWorkgroupSize
            // (from KernelSpecialization.MaxNumThreadsPerGroup, passed via
            // SpecializedValue<int>(groupDim)), use that exact value.
            // This is critical for explicitly grouped kernels where the
            // shared memory layout and ExclusiveScan thread count depend
            // on the compiled group size matching @workgroup_size.
            if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
            {
                WebGPUBackend.Log($"[WorkgroupSize] MaxWorkgroupSize={_generatorArgs.MaxWorkgroupSize}, IsExplicitlyGrouped={EntryPoint.IsExplicitlyGrouped}, IndexType={EntryPoint.IndexType}");
                WebGPUBackend.Log($"[WorkgroupSize] SharedAllocations count={_generatorArgs.SharedAllocations.Length}");
                foreach (var alloca in _generatorArgs.SharedAllocations)
                {
                    WebGPUBackend.Log($"[WorkgroupSize]   SharedAlloc: type={alloca.ElementType}, arraySize={alloca.ArraySize}");
                }
            }

            if (_generatorArgs.MaxWorkgroupSize.HasValue)
            {
                int wgSize = _generatorArgs.MaxWorkgroupSize.Value;
                if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WorkgroupSize] Using MaxWorkgroupSize={wgSize}");
                return EntryPoint.IndexType switch
                {
                    IndexType.Index1D => $"{wgSize}",
                    IndexType.Index2D => $"{(int)Math.Sqrt(wgSize)}, {(int)Math.Sqrt(wgSize)}",
                    IndexType.Index3D => $"{(int)Math.Cbrt(wgSize)}, {(int)Math.Cbrt(wgSize)}, {(int)Math.Cbrt(wgSize)}",
                    _ => $"{wgSize}"
                };
            }

            // For explicitly grouped kernels with shared memory, try to infer the workgroup
            // size from the largest shared memory allocation. ILGPU's algorithms (like RadixSort)
            // typically size shared memory proportional to groupSize * factor, and the allocation
            // size is known at compile time from the inlined SpecializedValue constant.
            if (EntryPoint.IsExplicitlyGrouped && _generatorArgs.SharedAllocations.Length > 0)
            {
                // Find the largest shared allocation
                long maxSharedElements = _generatorArgs.SharedAllocations.Allocas.Max(a => a.ArraySize);
                // Cap at the device's actual MaxNumThreadsPerGroup to avoid emitting a
                // @workgroup_size larger than what the device supports.  Without this cap
                // the heuristic could pick 512 or 1024 from shared-memory sizes while the
                // device (and the algorithm's dispatch) only supports 256, causing
                // Group.DimX to return the wrong value and corrupting all index math
                // (TileInfo, grid-stride loops, etc.).
                int maxAllowedWorkgroupSize = _generatorArgs.Backend.DefaultMaxWorkgroupSize ?? 1024;
                if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WorkgroupSize] ExplicitlyGrouped with shared memory. Max shared elements={maxSharedElements}, deviceMax={maxAllowedWorkgroupSize}");

                // Common ILGPU patterns: shared memory = groupSize * N where N is a small factor (1, 2, 4, ..., 64)
                // Try to find the largest power-of-2 factor that gives a reasonable groupSize (32..deviceMax)
                for (int factor = 1; factor <= 64; factor *= 2)
                {
                    long candidateGroupSize = maxSharedElements / factor;
                    if (candidateGroupSize >= 32 && candidateGroupSize <= maxAllowedWorkgroupSize && (candidateGroupSize & (candidateGroupSize - 1)) == 0)
                    {
                        if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WorkgroupSize] Inferred groupSize={candidateGroupSize} from shared[{maxSharedElements}]/factor={factor}, deviceMax={maxAllowedWorkgroupSize}");
                        return EntryPoint.IndexType switch
                        {
                            IndexType.Index1D => $"{candidateGroupSize}",
                            _ => $"{candidateGroupSize}"
                        };
                    }
                }
            }

            if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WorkgroupSize] Using default fallback (64)");
            // Default fallback for auto-grouped kernels where no specialization is provided
            return EntryPoint.IndexType switch
            {
                IndexType.Index1D => "64",
                IndexType.Index2D => "8, 8",
                IndexType.Index3D => "4, 4, 4",
                _ => "64"
            };
        }

        /// <summary>
        /// Enumerates every helper method that contributes IR to the final WGSL
        /// module: inline helpers (HelperMethods) and standalone-fn helpers
        /// (NonInlineMethods). Used by all scan passes that need to see the
        /// full call-graph IR. (rc.16 Bug D follow-up, 2026-05-05.)
        /// </summary>
        private IEnumerable<Method> EnumerateAllHelperMethods()
        {
            foreach (var (helperMethod, _) in _generatorArgs.HelperMethods)
                yield return helperMethod;
            foreach (var nonInlineMethod in _generatorArgs.NonInlineMethods)
                yield return nonInlineMethod;
        }

        /// <summary>
        /// Sets TypeGenerator.KernelUsesI64 and KernelUsesF64 by scanning the kernel's
        /// IR AND all helper methods' IR for Int64/Float64 types.
        /// Must be called at the start of GenerateCode() (before body generation) so that
        /// the TypeGenerator maps 64-bit types consistently during both body and header.
        /// </summary>
        private void SetEmulationFlags()
        {
            bool containsI64 = ContainsBasicValueType(BasicValueType.Int64);
            bool containsF64 = ContainsBasicValueType(BasicValueType.Float64);

            // Also scan helper methods' IR — inlined helpers (e.g., ExclusiveScan) may
            // introduce Int64/Float64 operations (like Index3D.Size overflow checks) that
            // are invisible to the kernel's own IR scan. Non-inlined helpers (standalone
            // fn defs) emit their bodies into the same WGSL module, so any 64-bit op in
            // those bodies also requires the emulation library — without this, the kernel
            // emits calls to i64_eq / i64_ge / f64_add / etc. but the corresponding fn
            // definitions are missing and the WGSL validator fails. (Tuvok's 2026-05-05
            // fn-definition path bug; rc.16 Bug D follow-up.)
            //
            // The helper scan must mirror ContainsBasicValueType's full coverage:
            //   (a) helper Method.Parameters — `long` / `double` / `ArrayView<long>`-style
            //       params are Int64/Float64 in IR but appear ONLY in Method.Parameters,
            //       not in any block's value list.
            //   (b) PrimitiveType result types in the helper's blocks (direct hits).
            //   (c) Pointer<Int64> / View<Int64> / Struct{Int64 ...} types via
            //       TypeContainsBasicValue, so an Alloca/LEA/SubViewValue whose Type wraps
            //       Int64 also flips the flag even when the inlined Load was eliminated.
            if (!containsI64 || !containsF64)
            {
                var bothFound = false;
                foreach (var helperMethod in EnumerateAllHelperMethods())
                {
                    // (a) parameter types
                    foreach (var param in helperMethod.Parameters)
                    {
                        if (!containsI64 && TypeContainsBasicValue(param.ParameterType, BasicValueType.Int64, new HashSet<TypeNode>()))
                            containsI64 = true;
                        if (!containsF64 && TypeContainsBasicValue(param.ParameterType, BasicValueType.Float64, new HashSet<TypeNode>()))
                            containsF64 = true;
                        if (containsI64 && containsF64) { bothFound = true; break; }
                    }
                    if (bothFound) break;
                    // (b) + (c) value types in blocks
                    foreach (var block in helperMethod.Blocks)
                    {
                        foreach (var valueEntry in block)
                        {
                            var vt = valueEntry.Value.Type;
                            if (!containsI64 && TypeContainsBasicValue(vt, BasicValueType.Int64, new HashSet<TypeNode>()))
                                containsI64 = true;
                            if (!containsF64 && TypeContainsBasicValue(vt, BasicValueType.Float64, new HashSet<TypeNode>()))
                                containsF64 = true;
                            if (containsI64 && containsF64) { bothFound = true; break; }
                        }
                        if (bothFound) break;
                    }
                    if (bothFound) break;
                }
            }

            TypeGenerator.KernelUsesI64 = Backend.EnableI64Emulation && containsI64;
            TypeGenerator.KernelUsesF64 = Backend.EnableF64Emulation && containsF64;
            // Dekker and Ozaki doubles are built from error-free transforms (TwoSum, Veltkamp split, two-product) whose
            // error terms a compiler may simplify away: WGSL lets an implementation reassociate (spec 15.7.5), and Mesa's
            // NIR (llvmpipe, and the Mesa Vulkan drivers Chrome uses on Linux) turns s = a + b; s - a into b, so every
            // error term came out 0 (19 Node WebGPU CI failures on llvmpipe, 2026-11-27). The library passes each rounded
            // intermediate through _f32_opq (an XOR with a zero it reads from the _scalar_params slot reserved here, which no
            // compiler can fold), so request that slot. Ieee mode is integer arithmetic and needs none.
            if (TypeGenerator.KernelUsesF64 == true && Backend.F64Mode != F64EmulationMode.Ieee && Backend.GuardF64ErrorTerms)
                System.Threading.Interlocked.Exchange(ref _generatorArgs.OpaqueZero[0], 1);
        }

        /// <summary>
        /// Checks whether ANY value in the kernel IR (parameters AND internal values)
        /// contains the specified BasicValueType.
        /// This scans the full IR because intermediate values (e.g. Grid.GlobalIndex.X → Int64,
        /// loop counters, comparisons) generate 64-bit IR operations that require the
        /// emulation library even when no kernel parameter uses 64-bit types.
        /// </summary>
        private bool ContainsBasicValueType(BasicValueType targetType)
        {
            // First check parameters
            int paramOffset = KernelParamOffset;
            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;
                if (TypeContainsBasicValue(param.ParameterType, targetType, new HashSet<TypeNode>()))
                    return true;
            }
            // Then check ALL values in all blocks (catches intermediate Int64/Float64 from
            // Grid.GlobalIndex.X, loop counters, comparison results, etc.)
            foreach (var block in Method.Blocks)
            {
                foreach (var value in block)
                {
                    if (value.Value.Type is PrimitiveType pt && pt.BasicValueType == targetType)
                        return true;
                }
            }
            return false;
        }

        private bool TypeContainsBasicValue(TypeNode type, BasicValueType targetType, HashSet<TypeNode> visited)
        {
            if (type == null || !visited.Add(type)) return false;
            if (type is PrimitiveType pt)
                return pt.BasicValueType == targetType;
            if (type is ViewType vt)
                return TypeContainsBasicValue(vt.ElementType, targetType, visited);
            if (type is global::ILGPU.IR.Types.PointerType ptr)
                return TypeContainsBasicValue(ptr.ElementType, targetType, visited);
            if (type is StructureType st)
            {
                foreach (var field in st.Fields)
                {
                    if (TypeContainsBasicValue(field, targetType, visited))
                        return true;
                }
            }
            return false;
        }

        private TypeNode GetBufferElementType(TypeNode type)
        {
            var current = type;
            while (current != null)
            {
                if (current is ViewType viewType) return viewType.ElementType;
                if (current is global::ILGPU.IR.Types.PointerType ptrType) return ptrType.ElementType;
                if (current is global::ILGPU.IR.Types.StructureType structType)
                {
                    // Refined Logic:
                    // 1. If this is a Wrapper Struct (like ArrayView2D/3D), its first field is the underlying View.
                    //    We MUST drill down to get the primitive element type (e.g., float).
                    // 2. If this is a Data Struct (user-defined struct), it is the element type itself.
                    //    We MUST return it as-is so we get 'array<MyStruct>'.

                    if (structType.NumFields > 0 && (structType.Fields[0] is ViewType || structType.Fields[0].ToString().Contains("View")))
                    {
                        current = structType.Fields[0];
                        continue;
                    }

                    return structType;
                }
                break;
            }
            return current; // Return whatever we resolved to
        }
        // Add this to your Properties region
        private HashSet<Value> _hoistedIndexFields = new HashSet<Value>();

        private void SetupIndexVariables()
        {
            // If the kernel is explicitly grouped (Shared Memory / Advanced), the user handles indices via Group.* intrinsics
            // However, we still need to map the main Kernel Index parameter if it exists.

            if (Method.Parameters.Count == 0) return;

            var indexParam = Method.Parameters[0];

            // Only map if strictly implicit OR if we detected an IndexType
            if (KernelParamOffset == 0) return;

            if (ReservesUserDimSlot)
            {
                // The dispatch's user dimension (ScalarPackingEntry.IsUserDim, slot 0): a runtime value, so one
                // pipeline serves every dispatch size. A load from read-only storage is uniform in WGSL's analysis,
                // as the override constant was.
                AppendLine("let _ilgpu_user_dim : u32 = _scalar_params[0];");
                if (UserDimSlotCount >= 2) AppendLine("let _ilgpu_user_dim_y : u32 = _scalar_params[1];");
                if (UserDimSlotCount >= 3) AppendLine("let _ilgpu_user_dim_z : u32 = _scalar_params[2];");
                _bodyReferencesScalarParams = true;
            }

            var indexVar = Allocate(indexParam);
            _hoistedIndexFields.Clear();

            // Auto-grouped range check: for implicitly grouped kernels, the dispatch may
            // launch more threads than data elements. Without a range check, WGSL's clamped
            // array indexing causes excess threads to overwrite the last valid element.
            //
            // However, we MUST skip the range check if the kernel uses subgroup operations
            // (subgroupShuffle, subgroupBroadcastFirst), group broadcast, or group reduce.
            // The early `return` introduces a non-uniform control flow path, and WGSL's
            // STATIC uniformity analysis will reject any subsequent subgroup/barrier calls
            // — even if the branch is never taken at runtime.
            // For such kernels, the user is responsible for ensuring the element count is a
            // multiple of the workgroup size, or the kernel must handle excess threads itself.
            bool kernelUsesUniformOps = _usesSubgroups || _usesBroadcast || _usesBarriers || _usesGroupReduce;
            bool needsRangeCheck = !EntryPoint.IsExplicitlyGrouped && !kernelUsesUniformOps;

            // 1D Kernel
            if (EntryPoint.IndexType == IndexType.Index1D)
            {
                // Map to global linear index, accounting for 2D dispatch fallback.
                // When the element count exceeds 65535×64, WebGPUAccelerator spills into
                // workY (workX=65535, workY=ceil(total/65535)). The full linear index is:
                //   (group_id.x + group_id.y * num_workgroups.x) * workgroup_size.x + local_index
                // When workY=1, group_id.y=0 → identical to the original 1D formula.
                AppendLine($"var {indexVar.Name} : i32 = i32(local_index + (group_id.x + group_id.y * num_workgroups.x) * workgroup_size.x);");
                if (needsRangeCheck)
                    AppendLine($"if (u32({indexVar.Name}) >= _ilgpu_user_dim) {{ return; }}");
            }
            // 2D Kernel
            else if (EntryPoint.IndexType == IndexType.Index2D)
            {
                // Map global_id.xy to vec2<i32>
                AppendLine($"var {indexVar.Name} : vec2<i32> = vec2<i32>(i32(global_id.x), i32(global_id.y));");
                if (needsRangeCheck)
                    AppendLine($"if (u32({indexVar.Name}.x) >= _ilgpu_user_dim || u32({indexVar.Name}.y) >= _ilgpu_user_dim_y) {{ return; }}");

                // Handle struct field access (index.X, index.Y) by pre-calculating them
                // This prevents "GetField" later from trying to access a struct field on a vec2
                foreach (var use in indexParam.Uses)
                {
                    if (use.Target is global::ILGPU.IR.Values.GetField gf)
                    {
                        var componentVar = Allocate(gf);
                        _hoistedIndexFields.Add(gf);
                        declaredVariables.Add(componentVar.Name); // Ensure it's marked as declared

                        string comp = gf.FieldSpan.Index == 0 ? "x" : "y";
                        AppendLine($"var {componentVar.Name} : i32 = {indexVar.Name}.{comp};"); // Use vector component
                    }
                }
            }
            // 3D Kernel
            else if (EntryPoint.IndexType == IndexType.Index3D)
            {
                // Map global_id.xyz to vec3<i32>
                AppendLine($"var {indexVar.Name} : vec3<i32> = vec3<i32>(i32(global_id.x), i32(global_id.y), i32(global_id.z));");
                if (needsRangeCheck)
                    AppendLine($"if (u32({indexVar.Name}.x) >= _ilgpu_user_dim || u32({indexVar.Name}.y) >= _ilgpu_user_dim_y || u32({indexVar.Name}.z) >= _ilgpu_user_dim_z) {{ return; }}");

                foreach (var use in indexParam.Uses)
                {
                    if (use.Target is global::ILGPU.IR.Values.GetField gf)
                    {
                        var componentVar = Allocate(gf);
                        _hoistedIndexFields.Add(gf);
                        declaredVariables.Add(componentVar.Name);

                        string comp = gf.FieldSpan.Index == 0 ? "x" : (gf.FieldSpan.Index == 1 ? "y" : "z");
                        AppendLine($"var {componentVar.Name} : i32 = {indexVar.Name}.{comp};");
                    }
                }
            }
            // LongIndex1D Kernel (grid-stride kernels, e.g. from LoadGridStrideKernel/accelerator.Reduce)
            // LongIndex1D is an emulated i64 (vec2<u32>) representing the 64-bit thread index.
            else if (EntryPoint.IndexType == IndexType.LongIndex1D)
            {
                // Map to emulated i64: pack the 32-bit global linear index into the low word.
                // Accounts for 2D dispatch fallback (same reasoning as Index1D above).
                AppendLine($"var {indexVar.Name} : vec2<u32> = vec2<u32>(u32(local_index) + (u32(group_id.x) + u32(group_id.y) * u32(num_workgroups.x)) * u32(workgroup_size.x), 0u); // LongIndex1D (emu_i64)");
                if (needsRangeCheck)
                    AppendLine($"if ({indexVar.Name}.x >= _ilgpu_user_dim) {{ return; }}");
            }
            // LongIndex2D Kernel
            else if (EntryPoint.IndexType == IndexType.LongIndex2D)
            {
                // Map to pair of emulated i64 (vec2<u32> per dimension)
                // This is rare - map to a struct with two emu_i64 fields for X and Y
                AppendLine($"var {indexVar.Name}_x : vec2<u32> = vec2<u32>(u32(global_id.x), 0u); // LongIndex2D X");
                AppendLine($"var {indexVar.Name}_y : vec2<u32> = vec2<u32>(u32(global_id.y), 0u); // LongIndex2D Y");
                if (needsRangeCheck)
                    AppendLine($"if (global_id.x >= _ilgpu_user_dim || global_id.y >= _ilgpu_user_dim_y) {{ return; }}");
                // Note: LongIndex2D field accesses may still need handling in GetField
            }
            // LongIndex3D Kernel
            else if (EntryPoint.IndexType == IndexType.LongIndex3D)
            {
                AppendLine($"var {indexVar.Name}_x : vec2<u32> = vec2<u32>(u32(global_id.x), 0u); // LongIndex3D X");
                AppendLine($"var {indexVar.Name}_y : vec2<u32> = vec2<u32>(u32(global_id.y), 0u); // LongIndex3D Y");
                AppendLine($"var {indexVar.Name}_z : vec2<u32> = vec2<u32>(u32(global_id.z), 0u); // LongIndex3D Z");
                if (needsRangeCheck)
                    AppendLine($"if (global_id.x >= _ilgpu_user_dim || global_id.y >= _ilgpu_user_dim_y || global_id.z >= _ilgpu_user_dim_z) {{ return; }}");
            }
            // An explicitly grouped kernel's Index1D/2D/3D first parameter: the value the launch passed (its
            // ScalarPackingEntry.IsExplicitIndex slots), an ordinary argument like on every other backend
            else if (ExplicitIndexSlotCount > 0)
            {
                int first = UserDimSlotCount;
                _bodyReferencesScalarParams = true;
                if (ExplicitIndexSlotCount == 1)
                    AppendLine($"var {indexVar.Name} : i32 = bitcast<i32>(_scalar_params[{first}]); // the Index1D argument");
                else
                {
                    var components = new System.Collections.Generic.List<string>();
                    for (int c = 0; c < ExplicitIndexSlotCount; c++)
                        components.Add($"bitcast<i32>(_scalar_params[{first + c}])");
                    AppendLine($"var {indexVar.Name} : vec{ExplicitIndexSlotCount}<i32> = vec{ExplicitIndexSlotCount}<i32>({string.Join(", ", components)}); // the Index{ExplicitIndexSlotCount}D argument");
                    foreach (var use in indexParam.Uses)
                    {
                        if (use.Target is global::ILGPU.IR.Values.GetField gf)
                        {
                            var componentVar = Allocate(gf);
                            _hoistedIndexFields.Add(gf);
                            declaredVariables.Add(componentVar.Name);
                            string comp = gf.FieldSpan.Index == 0 ? "x" : (gf.FieldSpan.Index == 1 ? "y" : "z");
                            AppendLine($"var {componentVar.Name} : i32 = {indexVar.Name}.{comp};");
                        }
                    }
                }
            }
            else
            {
                // Fallback: Default to 1D if we skipped the param but didn't match specific types
                // This protects against weird IndexType states
                AppendLine($"var {indexVar.Name} : i32 = i32(global_id.x); // Fallback mapping (IndexType={EntryPoint.IndexType})");
            }
        }


        // ─────────────────────────────────────────────────────────────
        //  Grid.IdxX / Grid.DimX linearization for 2D dispatch fallback
        // ─────────────────────────────────────────────────────────────

        /// <summary>
        /// Returns true if the kernel is logically 1D (auto-grouped Index1D, LongIndex1D,
        /// or explicitly grouped). For these kernels, when the workgroup count exceeds 65535
        /// and the accelerator falls back to 2D dispatch, Grid.IdxX and Grid.DimX must
        /// return linearized values so algorithms see a flat 1D workgroup namespace.
        /// True 2D/3D kernels (Index2D, Index3D, etc.) use actual multi-dimensional grids
        /// and should NOT be linearized.
        /// </summary>
        private bool? _shouldLinearizeGridX;

        /// <summary>
        /// Determines whether Grid.IdxX should use linearized 2D→1D mapping.
        /// Returns false for explicitly 2D/3D index types AND for LoadStreamKernel
        /// kernels that access Grid.IdxY or Grid.IdxZ (indicating true multi-dimensional
        /// grid semantics, not a 1D fallback split).
        /// </summary>
        private bool ShouldLinearizeGridX()
        {
            if (_shouldLinearizeGridX.HasValue)
                return _shouldLinearizeGridX.Value;

            _shouldLinearizeGridX = EntryPoint.IndexType switch
            {
                IndexType.Index2D => false,
                IndexType.Index3D => false,
                _ => !KernelUsesMultiDimensionalGrid(), // Check IR for Grid.IdxY/IdxZ usage
            };
            return _shouldLinearizeGridX.Value;
        }

        /// <summary>
        /// Scans the kernel IR to check if Grid.IdxY or Grid.IdxZ is accessed.
        /// If so, the kernel uses true multi-dimensional grid semantics and
        /// Grid.IdxX should NOT be linearized.
        /// </summary>
        private bool KernelUsesMultiDimensionalGrid()
        {
            foreach (var block in Method.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is GridIndexValue gridIdx &&
                        gridIdx.Dimension != DeviceConstantDimension3D.X)
                        return true;
                }
            }
            return false;
        }

        private bool? _kernelUsesGridIdxZ;
        /// <summary>
        /// Scans the kernel IR for Grid.IdxZ access. A 2D-grid kernel (uses Grid.IdxY but NOT
        /// Grid.IdxZ) leaves the Z dispatch dimension FREE, so the accelerator can fold an
        /// X-workgroup-count overflow (> maxComputeWorkgroupsPerDimension) into Z. When that
        /// happens, Grid.IdxX must reconstruct as group_id.x + group_id.z*num_workgroups.x and
        /// Grid.DimX as num_workgroups.x*num_workgroups.z. A true 3D-grid kernel (uses Grid.IdxZ)
        /// has no free Z dim, so the fold isn't applied and Grid.IdxX stays group_id.x.
        /// </summary>
        private bool KernelUsesGridIdxZ()
        {
            if (_kernelUsesGridIdxZ.HasValue)
                return _kernelUsesGridIdxZ.Value;
            bool found = EntryPoint.IndexType == IndexType.Index3D;
            if (!found)
                foreach (var block in Method.Blocks)
                    foreach (var entry in block)
                        if (entry.Value is GridIndexValue g && g.Dimension == DeviceConstantDimension3D.Z)
                        { found = true; break; }
            _kernelUsesGridIdxZ = found;
            return found;
        }

        /// <summary>
        /// Override: Grid.IdxX returns the linearized workgroup index for 1D kernels.
        /// When 2D dispatch fallback is used (workY > 1), group_id.x alone is wrong;
        /// the full linear index is group_id.x + group_id.y * num_workgroups.x.
        /// For 1D dispatch (workY=1), group_id.y=0 so this is a no-op.
        /// </summary>
        public override void GenerateCode(GridIndexValue value)
        {
            var target = Load(value);
            Declare(target);

            if (value.Dimension == DeviceConstantDimension3D.X && ShouldLinearizeGridX())
            {
                // 1D kernel: X overflow folds into Y → reconstruct the flat group index.
                AppendLine($"{target} = i32(group_id.x + group_id.y * num_workgroups.x);");
            }
            else if (value.Dimension == DeviceConstantDimension3D.X && !KernelUsesGridIdxZ())
            {
                // 2D kernel (uses Grid.IdxY, Z free): X overflow folds into Z → reconstruct via z.
                // Backward-compatible: when not folded, num_workgroups.z=1 and group_id.z=0 → group_id.x.
                AppendLine($"{target} = i32(group_id.x + group_id.z * num_workgroups.x);");
            }
            else
            {
                string dim = value.Dimension switch
                {
                    DeviceConstantDimension3D.X => "x",
                    DeviceConstantDimension3D.Y => "y",
                    DeviceConstantDimension3D.Z => "z",
                    _ => "x"
                };
                AppendLine($"{target} = i32(group_id.{dim});");
            }
        }

        /// <summary>
        /// Override: Grid.DimX returns the total workgroup count for 1D kernels.
        /// When 2D dispatch fallback splits workgroups into (workX, workY),
        /// the total is num_workgroups.x * num_workgroups.y (not just num_workgroups.x).
        /// For 1D dispatch (workY=1), this is num_workgroups.x * 1 = same result.
        /// </summary>
        public override void GenerateCode(GridDimensionValue value)
        {
            var target = Load(value);
            Declare(target);

            if (value.Dimension == DeviceConstantDimension3D.X && ShouldLinearizeGridX())
            {
                // 1D kernel: X folded into Y → logical Grid.DimX = num_workgroups.x * num_workgroups.y.
                AppendLine($"{target} = i32(num_workgroups.x * num_workgroups.y);");
            }
            else if (value.Dimension == DeviceConstantDimension3D.X && !KernelUsesGridIdxZ())
            {
                // 2D kernel: X folded into Z (exact fold X*Z=logicalX) → Grid.DimX = num_workgroups.x*num_workgroups.z.
                // Backward-compatible: num_workgroups.z=1 when not folded.
                AppendLine($"{target} = i32(num_workgroups.x * num_workgroups.z);");
            }
            else
            {
                string dim = value.Dimension switch
                {
                    DeviceConstantDimension3D.X => "x",
                    DeviceConstantDimension3D.Y => "y",
                    DeviceConstantDimension3D.Z => "z",
                    _ => "x"
                };
                AppendLine($"{target} = i32(num_workgroups.{dim});");
            }
        }

        /// <summary>
        /// Group.DimX override that clamps X-dim to min(workgroup_size.x, _ilgpu_user_dim)
        /// for auto-grouped kernels with an extent override constant. Closes
        /// `Tests23_GroupDimX_Clamps_To_Extent_OnUnitDispatch` — the IL emits a clamp
        /// pre-fix on CUDA / OpenCL, and WebGPU should honor the same semantic. The
        /// WGSL @workgroup_size attribute is fixed at compile time (= customGroupSize),
        /// so we can't change the actual workgroup size per-dispatch; we instead expose
        /// the clamped value to user code via Group.DimX. The OOB range check at the
        /// top of main() already prevents excess threads from running, so this just
        /// makes the user-visible Group.DimX consistent with the IL clamp.
        ///
        /// Y / Z dims and explicitly-grouped kernels fall through to the base behavior.
        /// </summary>
        public override void GenerateCode(GroupDimensionValue value)
        {
            // Only override the X dim, and only for auto-grouped kernels where
            // `_ilgpu_user_dim` is declared (matches the condition in GenerateHeader).
            if (value.Dimension == DeviceConstantDimension3D.X
                && !EntryPoint.IsExplicitlyGrouped
                && KernelParamOffset > 0)
            {
                var target = Load(value);
                Declare(target);
                AppendLine($"{target} = i32(min(workgroup_size.x, _ilgpu_user_dim));");
                return;
            }
            base.GenerateCode(value);
        }

        /// <summary>
        /// Pre-scans parameters to identify which buffers use emulated 64-bit types.
        /// This MUST run before HoistCrossBlockVariables and body generation so that
        /// LoadElementAddress and Load/Store can check if a param needs emulation.
        /// </summary>
        private void PreScanEmulatedParameters()
        {
            int paramOffset = KernelParamOffset;
            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                var elementType = GetBufferElementType(param.ParameterType);
                var wgslType = TypeGenerator[elementType];

                if (Backend.EnableF64Emulation && wgslType == "emu_f64")
                {
                    _emulatedF64Params.Add(param.Index);
                }
                else if (Backend.EnableI64Emulation && (wgslType == "emu_i64" || wgslType == "emu_u64"))
                {
                    _emulatedI64Params.Add(param.Index);
                }

                // Pre-scan sub-word element types so SetupParameterBindings and
                // GenerateHeader can both detect them before body generation runs.
                IsMultiDim(param, out _, out var isView, out _, out _, out _);
                if (isView && elementType is PrimitiveType preScanPt)
                {
                    switch (preScanPt.BasicValueType)
                    {
                        case BasicValueType.Int8:
                            _subWordParams[param.Index] = 1;
                            // Detect unsigned (byte) via CLR param type
                            {
                                int userIdx8 = param.Index - KernelParamOffset;
                                if (userIdx8 >= 0 && userIdx8 < EntryPoint.Parameters.Count)
                                {
                                    var clrType8 = EntryPoint.Parameters[userIdx8];
                                    if (clrType8.IsGenericType)
                                    {
                                        var genArgs8 = clrType8.GetGenericArguments();
                                        if (genArgs8.Length > 0 && genArgs8[0] == typeof(byte))
                                            _subWordUnsignedParams.Add(param.Index);
                                    }
                                }
                            }
                            break;
                        case BasicValueType.Int16:
                            _subWordParams[param.Index] = 2;
                            // Detect unsigned (ushort) via CLR param type from EntryPoint.Parameters.
                            // EntryPoint.Parameters[N] is the CLR Type of user param N (0-based).
                            // For stream kernels with KernelParamOffset=1, IR param.Index=1 maps to
                            // user param 0 (the first user param after the auto-generated Index1D).
                            {
                                int userIdx = param.Index - KernelParamOffset;
                                if (userIdx >= 0 && userIdx < EntryPoint.Parameters.Count)
                                {
                                    var clrParamType = EntryPoint.Parameters[userIdx];
                                    // Check if this is ArrayView<ushort> or similar generic with ushort element
                                    if (clrParamType.IsGenericType)
                                    {
                                        var genArgs = clrParamType.GetGenericArguments();
                                        if (genArgs.Length > 0 && genArgs[0] == typeof(ushort))
                                            _subWordUnsignedParams.Add(param.Index);
                                    }
                                }
                            }
                            break;
                        case BasicValueType.Float16:
                            if (!Backend.HasShaderF16)
                            {
                                _subWordParams[param.Index] = 2;
                                _subWordFloat16Params.Add(param.Index);
                            }
                            break;
                        case BasicValueType.BFloat16:
                            _subWordParams[param.Index] = 2;
                            _subWordBFloat16Params.Add(param.Index);
                            break;
                        case BasicValueType.Float8E4M3:
                            _subWordParams[param.Index] = 1;
                            _subWordFloat8Params[param.Index] = true;
                            break;
                        case BasicValueType.Float8E5M2:
                            _subWordParams[param.Index] = 1;
                            _subWordFloat8Params[param.Index] = false;
                            break;
                        case BasicValueType.Float4E2M1:
                            _subWordParams[param.Index] = 1; // FP4 always emulated = 1 byte (nibble in low 4 bits)
                            _subWordFloat4Params.Add(param.Index);
                            break;
                        case BasicValueType.QInt4:
                            _subWordParams[param.Index] = 1; // packed 4-bit (2 nibbles/byte, 8/word)
                            _subWordQInt4Params.Add(param.Index);
                            // Detect unsigned (QUInt4) via CLR param type - BasicValueType.QInt4 is
                            // shared by signed QInt4 and unsigned QUInt4, so the packed load must
                            // zero-extend (0..15) instead of sign-extend (-8..7) for QUInt4.
                            {
                                int userIdxQ4 = param.Index - KernelParamOffset;
                                if (userIdxQ4 >= 0 && userIdxQ4 < EntryPoint.Parameters.Count)
                                {
                                    var clrTypeQ4 = EntryPoint.Parameters[userIdxQ4];
                                    if (clrTypeQ4.IsGenericType)
                                    {
                                        var genArgsQ4 = clrTypeQ4.GetGenericArguments();
                                        if (genArgsQ4.Length > 0 && genArgsQ4[0] == typeof(QUInt4))
                                            _subWordUnsignedParams.Add(param.Index);
                                    }
                                }
                            }
                            break;
                    }
                }
            }
        }

        private void HoistCrossBlockVariables(IEnumerable<BasicBlock> blocks)
        {
            var defBlocks = new Dictionary<Value, BasicBlock>();
            _hoistedPrimitives.Clear(); // Initialize the restored set
            _crossBlockPointers.Clear();
            _crossBlockPointerExprs.Clear();
            _crossBlockElementPointers.Clear();

            foreach (var block in blocks)
                foreach (var value in block)
                    defBlocks[value.Value] = block;

            foreach (var block in blocks)
            {
                foreach (var value in block)
                {
                    // CRITICAL: Skip NewView to prevent hoisting pointer logic
                    if (value.Value is global::ILGPU.IR.Values.NewView) continue;

                    if (value.Value is PhiValue)
                    {
                        _hoistedPrimitives.Add(value.Value);
                    }

                    // FIX: Hoist UnaryArithmeticValue and BinaryArithmeticValue results
                    // These are math intrinsics (Abs, Min, Max, etc.) that may be reused
                    // across branches in structured control flow, causing scope issues
                    if (value.Value is global::ILGPU.IR.Values.UnaryArithmeticValue ||
                        value.Value is global::ILGPU.IR.Values.BinaryArithmeticValue)
                    {
                        if (!value.Value.Type.IsPointerType && !value.Value.Type.IsVoidType)
                        {
                            _hoistedPrimitives.Add(value.Value);
                        }
                    }

                    foreach (var use in value.Value.Uses)
                    {
                        if (defBlocks.TryGetValue(use.Target, out var defBlock) && defBlock != block)
                        {
                            // CRITICAL FIX: Skip hoisting values whose IR type is ViewType.
                            // ViewType values (ArrayView references extracted via GetField from
                            // parameter structs) will be aliased to buffer bindings by
                            // GenerateCode(LoadElementAddress) which emits "let v_X = &paramY[offset];".
                            // Hoisting them as "var v_X : <element_type> = 0;" causes a redeclaration
                            // conflict because TypeGenerator maps ViewType to its element type.
                            bool isViewType = value.Value.Type is global::ILGPU.IR.Types.ViewType;

                            if (!value.Value.Type.IsPointerType && !value.Value.Type.IsVoidType && !isViewType)
                            {
                                _hoistedPrimitives.Add(value.Value);
                            }
                            // Track cross-block LoadElementAddress pointers for inline substitution
                            else if (value.Value.Type.IsPointerType && value.Value is LoadElementAddress)
                            {
                                _crossBlockPointers.Add(value.Value);
                            }
                        }
                    }
                }
            }

            foreach (var val in _hoistedPrimitives)
            {
                var variable = Allocate(val);
                var wgslType = TypeGenerator[val.Type];
                var basicType = val.Type.BasicValueType;


                string init = " = 0";
                // A structure (or any non-scalar) has no literal zero: `var v : struct_N = 0;` fails shader creation
                // ("expected struct_N, got AbstractInt" - SpawnDev.Codecs WebPLossyEncodeRowKernel, 2026-10-23).
                // WGSL zero-initializes a function-scope var without an initializer.
                if (basicType == BasicValueType.None) init = "";
                else if (basicType == BasicValueType.Int1) init = " = false";
                else if (basicType == BasicValueType.Float16 || basicType == BasicValueType.Float32) init = " = 0.0";
                else if (basicType == BasicValueType.Float64)
                {
                    // emu_f64 is emulated as vec2<f32> when emulation is enabled
                    if (wgslType == "emu_f64")
                    {
                        if (Backend.UseOzakiF64Emulation)
                            init = " = emu_f64(0.0, 0.0, 0.0, 0.0)";
                        else if (Backend.UseIeeeF64Emulation)
                            init = " = emu_f64(0u, 0u)";
                        else
                            init = " = emu_f64(0.0, 0.0)";
                    }
                    else
                        init = " = 0.0";
                }
                else if (basicType == BasicValueType.Int64)
                {
                    // emu_i64 is emulated as vec2<u32> when emulation is enabled
                    if (wgslType == "emu_i64" || wgslType == "emu_u64")
                        init = " = emu_i64(0u, 0u)";
                    else
                        init = " = 0";
                }

                // WGSL: pointer types are not constructible — skip 'var' declaration for them.
                // The IR-level IsPointerType filter earlier may not catch all cases because some
                // IR types (StructureType containing pointers) are mapped to ptr<> by TypeGenerator.
                if (wgslType.StartsWith("ptr<"))
                {
                    if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[DIAG-HOIST-SKIP] Skipping ptr type hoist for {variable.Name} : {wgslType}, IR type={val.Type}, kind={val.GetType().Name}");
                    continue;
                }

                if (WebGPU.Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[DIAG-HOIST-EMIT] Emitting hoisted var {variable.Name} : {wgslType}, IR type={val.Type}, kind={val.GetType().Name}");
                AppendLine($"var {variable.Name} : {wgslType}{init};");
                declaredVariables.Add(variable.Name);
            }
        }

        /// <summary>
        /// <see cref="IsMultiDim(TypeNode, out bool, out bool, out bool, out bool, out bool)"/> for a kernel
        /// parameter, decided by its .NET type first, the way the dispatcher binds it: a value type that is not an
        /// <see cref="IArrayView"/> is a body struct (the dispatcher flattens it into its fields), never a view.
        /// </summary>
        /// <remarks>
        /// The structural rule alone reads a user struct with ONE view by its field count: `{ ArrayView&lt;byte&gt;
        /// Bytes; int A, B, C, D, E; }` flattens to 6 fields and looked like an ArrayView3D, so the layout got a
        /// stride binding the dispatcher never builds ("layout expects 5 binding(s), but only 4 entries were
        /// built", 2026-10-25, SpawnDev.Codecs SilkShellCoderTestKernel).
        /// </remarks>
        void IsMultiDim(global::ILGPU.IR.Values.Parameter param, out bool isMultiDim, out bool isView, out bool is1DView, out bool is2DView, out bool is3DView)
        {
            if (param.ParameterType is global::ILGPU.IR.Types.StructureType
                && SpawnDev.ILGPU.CodeGen.KernelParameterKinds.IsUserStruct(EntryPoint, param.Index))
            {
                isMultiDim = isView = is1DView = is2DView = is3DView = false;
                return;
            }
            IsMultiDim(param.ParameterType, out isMultiDim, out isView, out is1DView, out is2DView, out is3DView);
        }

        void IsMultiDim(TypeNode ParameterType, out bool isMultiDim, out bool isView, out bool is1DView, out bool is2DView, out bool is3DView)
        {
            is1DView = false;
            is2DView = false;
            is3DView = false;
            isMultiDim = false;
            isView = false;

            // 0. Direct ViewType Check — for stream kernels where the IR type is View<T> directly
            if (ParameterType is ViewType)
            {
                isView = true;
                is1DView = true;
                return;
            }

            string typeName = ParameterType.ToString();

            // 1. Direct String Check (works for C# types if available, but unreliable for IR strings)
            bool isStringView = typeName.Contains("ArrayView");

            // 2. Structural Check on ParameterType (The Wrapper Struct)
            if (ParameterType is global::ILGPU.IR.Types.StructureType st)
            {
                // Check if it looks like an ArrayView wrapper (Field 0 is View)
                if (st.NumFields > 0 && (st.Fields[0] is ViewType || st.Fields[0].ToString().Contains("View")))
                {
                    // Discriminate "single ArrayView wrapper" from "body struct with multiple
                    // ArrayView fields". A 1D ArrayView wrapper has 3 fields with exactly one
                    // ViewType (field 0); 2D has 4 fields with one ViewType; 3D has 6 fields
                    // with one ViewType. A body struct with 2 ArrayView1D fields ALSO has 6
                    // fields (2 × {BaseView, Extent, Stride}) but with TWO ViewType fields.
                    // Count actual ViewType fields to disambiguate. Surfaced 2026-05-04 by
                    // Tests23_TwoShortBodyStructDense — was being treated as a 3D ArrayView
                    // (false isView=true, false is3DView=true) because NumFields==6.
                    int viewFieldCount = 0;
                    for (int fi = 0; fi < st.NumFields; fi++)
                    {
                        if (st.Fields[fi] is ViewType || st.Fields[fi].ToString().Contains("View"))
                            viewFieldCount++;
                    }
                    if (viewFieldCount > 1)
                    {
                        // Multi-view body struct — leave isView=false; the body-struct
                        // codegen path will handle each field individually.
                        return;
                    }

                    isView = true;

                    if (st.NumFields == 6 || st.NumFields == 4) // 3D (6 fields usually), 2D (4 fields)
                    {
                        isMultiDim = true;
                        if (st.NumFields == 6) is3DView = true;
                        else is2DView = true;
                    }
                    else if (st.NumFields == 3)
                    {
                        is1DView = true;
                        isMultiDim = false; // 1D doesn't need stride buffers, so we treat as "not multi dim" for stride purposes
                    }
                }
            }

            // 3. Fallback: Combine String check with Structural properties
            if (!isView && isStringView)
            {
                isView = true;
                if (typeName.Contains("2D") || typeName.Contains("3D")) isMultiDim = true;
                if (typeName.Contains("3D")) is3DView = true;
                else if (typeName.Contains("2D")) is2DView = true;
                else if (typeName.Contains("1D")) is1DView = true;
            }
        }

        private void SetupParameterBindings()
        {
            // NOTE: GenerateHeader() runs AFTER body generation in ILGPU's pipeline,
            // so _scalarManifest is not yet populated. We must replicate the same
            // classification logic here to determine which params are packed scalars.
            // Both this method and GenerateHeader iterate Method.Parameters in the same
            // order, so the slot offsets will match.

            int paramOffset = KernelParamOffset;

            // First pass: classify all params and compute slot offsets for packed scalars
            var packedScalarSlots = new Dictionary<int, (int slot, int slotCount, string wgslType, bool isEmuF64, bool isEmuI64)>();
            int scalarSlotOffset = FirstScalarSlot;

            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                // Body struct params: their user-scalar fields CONSUME packed-scalar slots
                // (ScanBodyStructParams assigned fieldInfo.ScalarSlot for each). If we just
                // `continue` here we leave scalarSlotOffset stale and any TRAILING packed
                // scalar gets the WRONG slot index in its `_scalar_params[N]` emit — the
                // emitted index falls in the body struct's slot range, reading D0/D1/etc
                // values instead of the actual scalar input. Repro:
                // TensorViewStructParam_HelperPattern_1DOutput_Indexes_Correctly (two
                // TensorView-shaped body structs followed by float/float/int trailing
                // scalars - scaleA/scaleB/mode all read body-struct dim slots and
                // produced garbage on WebGPU + WebGL).
                //
                // Advance scalarSlotOffset by the body struct's user-scalar consumption
                // (skipping view + view-metadata fields) so the trailing-scalar slot math
                // matches GenerateHeader.
                if (_bodyStructParams.TryGetValue(param.Index, out var bsFields))
                {
                    foreach (var bf in bsFields)
                    {
                        if (bf.IsView || bf.IsViewMetadata) continue;
                        var bsScalarElemType = GetBufferElementType(bf.FieldType);
                        var bsWgslType = TypeGenerator[bsScalarElemType];
                        bool bsIsEmuF64 = Backend.EnableF64Emulation && bsWgslType == "emu_f64";
                        bool bsIsEmuI64 = Backend.EnableI64Emulation && (bsWgslType == "emu_i64" || bsWgslType == "emu_u64");
                        scalarSlotOffset += (bsIsEmuF64 || bsIsEmuI64) ? 2 : 1;
                    }
                    continue;
                }

                IsMultiDim(param, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);
                bool isStruct = param.ParameterType is global::ILGPU.IR.Types.StructureType && !isView;
                bool isAtomic = _atomicParameters.Contains(param.Index);

                // Does this param get its own binding? (same logic as GenerateHeader)
                bool ownBinding = isView || isStruct || isAtomic;

                if (!ownBinding)
                {
                    // This is a packed scalar
                    var elementType = GetBufferElementType(param.ParameterType);
                    var wgslType = TypeGenerator[elementType];

                    bool isEmuF64 = Backend.EnableF64Emulation && wgslType == "emu_f64";
                    bool isEmuI64 = Backend.EnableI64Emulation && (wgslType == "emu_i64" || wgslType == "emu_u64");

                    int slotCount = (isEmuF64 || isEmuI64) ? 2 : 1;
                    packedScalarSlots[param.Index] = (scalarSlotOffset, slotCount, wgslType, isEmuF64, isEmuI64);
                    scalarSlotOffset += slotCount;
                }
            }

            // Second pass: emit variable declarations
            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;
                var variable = Allocate(param);

                IsMultiDim(param, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);

                // --- BODY STRUCT: create individual field variables ---
                if (_bodyStructParams.TryGetValue(param.Index, out var fieldInfos))
                {
                    // The param variable itself is allocated but not used directly.
                    // Instead, create individual variables for each field.
                    // Record each view field's element BasicValueType keyed by its binding name, so the
                    // length field (processed later in this same loop) can derive elements-per-word from
                    // the ELEMENT TYPE directly - robust against the scattered, order-dependent
                    // _subWordParams registration (QInt4 was missing from several sites -> view.Length
                    // was the bare WORD count -> the radix sort processed half its packed keys).
                    var bsViewElemTypes = new Dictionary<string, BasicValueType>();
                    for (int fi = 0; fi < fieldInfos.Count; fi++)
                    {
                        var fieldInfo = fieldInfos[fi];
                        string fieldVarName = $"{variable.Name}_f{fi}";
                        _bodyStructFieldVars[(param.Index, fi)] = fieldVarName;
                        declaredVariables.Add(fieldVarName);

                        if (fieldInfo.IsView)
                        {
                            // View field: create a pointer to the view buffer (a 'let' pointer alias)
                            // Track the var name as a pointer alias so the post-processor won't
                            // convert 'let v_28 = v_27_f0;' to 'v_28 = v_27_f0;' (pointer→i32 error).
                            _viewPointerVarNames.Add(fieldVarName);
                            if (GetBufferElementType(fieldInfo.FieldType) is PrimitiveType bsViewPt)
                                bsViewElemTypes[fieldInfo.BindingName] = bsViewPt.BasicValueType;
                            AppendLine($"let {fieldVarName} = &{fieldInfo.BindingName};");
                        }
                        else if (fieldInfo.IsViewMetadata)
                        {
                            // View metadata field: use arrayLength() for length, 0 for flags
                            if (fieldInfo.IsLengthField)
                            {
                                // Length field: use arrayLength(&bindingName) cast to i32
                                // The IR type is Int64, but we use i32 since WGSL doesn't have i64 natively
                                var scalarElemType = GetBufferElementType(fieldInfo.FieldType);
                                var scalarWgslType = TypeGenerator[scalarElemType];
                                bool isEmuI64 = Backend.EnableI64Emulation && (scalarWgslType == "emu_i64" || scalarWgslType == "emu_u64");

                                // For packed-struct view fields, the CPU sends the true element count
                                // in a dedicated scalar slot (ViewCountSlot). Use that instead of
                                // arrayLength(), because arrayLength() returns CPU-allocation-bytes/4 u32s
                                // which does NOT equal element_count when CPU_element_size != GPU_packed_size.
                                // E.g. RadixSortPair<double,int>: CPU=16 bytes=4 u32s, GPU-packed=3 u32s.
                                // So arrayLength()/3 = (count*4)/3 ≠ count. Use _scalar_params[slot] instead.
                                string lengthExpr;
                                if (fieldInfo.ViewCountSlot >= 0)
                                {
                                    lengthExpr = $"i32(_scalar_params[{fieldInfo.ViewCountSlot}])";
                                }
                                else
                                {
                                    lengthExpr = $"i32(arrayLength(&{fieldInfo.AssociatedViewBindingName}))";
                                    // SUB-WORD VIEWS: the buffer is packed into atomic<u32> (N elements
                                    // per word), so arrayLength() returns the WORD count, not the logical
                                    // element count. Multiply by elements-per-word (4 / elementByteSize) to
                                    // recover view.Length — mirrors the GetViewLength override, keyed off the
                                    // same _subWordParams registration. Without this, view.Length read off
                                    // the view-struct metadata field was HALF for bf16/Int16 (quarter for
                                    // Int8), so e.g. the native bf16 radix sort only processed half its keys
                                    // and sorted wrong. _subWordParams holds bf16/Int8/Int16 always and Half
                                    // only when emulated (native shader-f16 = array<f16>, length is exact).
                                    // Packed QInt4 (8/word) is derived straight from the view field's
                                    // ELEMENT TYPE (recorded above), NOT _subWordParams - that
                                    // registration is path/order-dependent and had QInt4 gaps, so some
                                    // radix kernels emitted bare arrayLength() (HALF the count).
                                    if (bsViewElemTypes.TryGetValue(fieldInfo.AssociatedViewBindingName, out var bsLenElem)
                                        && (bsLenElem == BasicValueType.QInt4
                                            || bsLenElem == BasicValueType.Float4E2M1))
                                    {
                                        // Packed 4-bit (QInt4/QUInt4 AND FP4): TRUE 8 nibbles per word.
                                        lengthExpr = $"({lengthExpr} * 8)";
                                    }
                                    else if (_subWordParams.TryGetValue(param.Index, out var swMetaElemSize))
                                    {
                                        int swElemsPerWord = 4 / swMetaElemSize; // 4 Int8/FP8, 2 Int16/F16/bf16
                                        if (swElemsPerWord > 1)
                                            lengthExpr = $"({lengthExpr} * {swElemsPerWord})";
                                    }
                                }

                                if (isEmuI64)
                                    AppendLine($"var {fieldVarName} = i64_from_i32({lengthExpr});");
                                else
                                    AppendLine($"var {fieldVarName} = {lengthExpr};");
                            }
                            else
                            {
                                // Flag field: use 0 (unused in WGSL)
                                AppendLine($"var {fieldVarName} = 0;");
                            }
                        }
                        else
                        {
                            // User scalar field: read from _scalar_params
                            _bodyReferencesScalarParams = true;
                            int slot = fieldInfo.ScalarSlot;
                            var scalarElemType = GetBufferElementType(fieldInfo.FieldType);
                            var scalarWgslType = TypeGenerator[scalarElemType];
                            bool isEmuF64 = Backend.EnableF64Emulation && scalarWgslType == "emu_f64";
                            bool isEmuI64 = Backend.EnableI64Emulation && (scalarWgslType == "emu_i64" || scalarWgslType == "emu_u64");

                            if (isEmuF64)
                                AppendLine($"var {fieldVarName} = f64_from_ieee754_bits(_scalar_params[{slot}], _scalar_params[{slot + 1}]);");
                            else if (isEmuI64)
                                // Use the correct type constructor (emu_i64 or emu_u64) so the WGSL type
                                // tracker assigns the right signedness for subsequent comparisons.
                                // Using emu_i64 for ulong would cause unsigned comparisons (u64_lt) to fall
                                // back to signed (i64_lt), breaking MinUInt64 (0xFFFF... as signed = -1).
                                AppendLine($"var {fieldVarName} = {scalarWgslType}(_scalar_params[{slot}], _scalar_params[{slot + 1}]);");
                            else if (scalarWgslType == "u32")
                                AppendLine($"var {fieldVarName} = _scalar_params[{slot}];");
                            else if (scalarWgslType == "i32")
                                AppendLine($"var {fieldVarName} = bitcast<i32>(_scalar_params[{slot}]);");
                            else if (scalarWgslType == "f32"
                                && scalarElemType.BasicValueType == BasicValueType.BFloat16)
                                // Sub-word emulated scalar field: widen the 2-byte storage bits (see the
                                // direct-param case below) instead of bitcast<f32> (= near-zero denormal).
                                AppendLine($"var {fieldVarName} = _bf16_to_f32(_scalar_params[{slot}] & 0xffffu);");
                            else if (scalarWgslType == "f32"
                                && scalarElemType.BasicValueType == BasicValueType.Float16)
                                AppendLine($"var {fieldVarName} = _f16_to_f32(_scalar_params[{slot}] & 0xffffu);");
                            else if (scalarWgslType == "f32"
                                && scalarElemType.BasicValueType == BasicValueType.Float8E4M3)
                                AppendLine($"var {fieldVarName} = _e4m3_to_f32(_scalar_params[{slot}] & 0xffu);");
                            else if (scalarWgslType == "f32"
                                && scalarElemType.BasicValueType == BasicValueType.Float8E5M2)
                                AppendLine($"var {fieldVarName} = _e5m2_to_f32(_scalar_params[{slot}] & 0xffu);");
                            else if (scalarWgslType == "f32"
                                && scalarElemType.BasicValueType == BasicValueType.Float4E2M1)
                                AppendLine($"var {fieldVarName} = _e2m1_to_f32(_scalar_params[{slot}] & 0x0fu);");
                            else if (scalarWgslType == "f32")
                                AppendLine($"var {fieldVarName} = bitcast<f32>(_scalar_params[{slot}]);");
                            else
                                AppendLine($"var {fieldVarName} = {BitcastFromU32($"_scalar_params[{slot}]", scalarWgslType)};");
                        }
                    }
                    continue; // Skip normal variable declaration for this param
                }


                // Check if this param is packed
                if (packedScalarSlots.TryGetValue(param.Index, out var packInfo))
                {
                    // --- PACKED SCALAR: read from _scalar_params buffer ---
                    _bodyReferencesScalarParams = true;
                    int slot = packInfo.slot;

                    if (packInfo.isEmuF64)
                    {
                        AppendLine($"var {variable.Name} = f64_from_ieee754_bits(_scalar_params[{slot}], _scalar_params[{slot + 1}]);");
                    }
                    else if (packInfo.isEmuI64)
                    {
                        AppendLine($"var {variable.Name} = {packInfo.wgslType}(_scalar_params[{slot}], _scalar_params[{slot + 1}]);");
                    }
                    else
                    {
                        // Standard scalar: bitcast from u32 to the target type
                        string wgslType = packInfo.wgslType;
                        if (wgslType == "u32")
                        {
                            AppendLine($"var {variable.Name} = _scalar_params[{slot}];");
                        }
                        else if (wgslType == "i32")
                        {
                            AppendLine($"var {variable.Name} = bitcast<i32>(_scalar_params[{slot}]);");
                        }
                        else if (wgslType == "f32")
                        {
                            // A sub-word EMULATED scalar (bf16 always; Half without shader-f16) computes
                            // as f32 (wgslType "f32") but the host packs its 2-byte STORAGE bits in the
                            // slot's low 16 - a plain bitcast<f32> reads a near-zero denormal (the
                            // scalar-arrives-as-0 bug). Widen the raw bits like a buffer-element load.
                            if (param.BasicValueType == BasicValueType.BFloat16)
                                AppendLine($"var {variable.Name} = _bf16_to_f32(_scalar_params[{slot}] & 0xffffu);");
                            else if (param.BasicValueType == BasicValueType.Float16)
                                AppendLine($"var {variable.Name} = _f16_to_f32(_scalar_params[{slot}] & 0xffffu);");
                            else if (param.BasicValueType == BasicValueType.Float8E4M3)
                                AppendLine($"var {variable.Name} = _e4m3_to_f32(_scalar_params[{slot}] & 0xffu);");
                            else if (param.BasicValueType == BasicValueType.Float8E5M2)
                                AppendLine($"var {variable.Name} = _e5m2_to_f32(_scalar_params[{slot}] & 0xffu);");
                            else if (param.BasicValueType == BasicValueType.Float4E2M1)
                                AppendLine($"var {variable.Name} = _e2m1_to_f32(_scalar_params[{slot}] & 0x0fu);");
                            else
                                AppendLine($"var {variable.Name} = bitcast<f32>(_scalar_params[{slot}]);");
                        }
                        else
                        {
                            AppendLine($"var {variable.Name} = {BitcastFromU32($"_scalar_params[{slot}]", wgslType)};");
                        }
                    }
                    continue;
                }

                // --- NON-PACKED: original binding logic ---
                if (!isView)
                {
                    bool isAtomic = _atomicParameters.Contains(param.Index);
                    bool isStruct = param.ParameterType is global::ILGPU.IR.Types.StructureType;

                    if (isAtomic)
                    {
                        AppendLine($"let {variable.Name} = &param{param.Index};");
                    }
                    else if (isStruct)
                    {
                        if (isMultiDim)
                        {
                            AppendLine($"let {variable.Name} = &param{param.Index};");
                        }
                        else
                        {
                            AppendLine($"let {variable.Name} = &param{param.Index}[0];");
                        }
                    }
                    else
                    {
                        // Non-packed scalar that has its own binding (shouldn't normally happen,
                        // but kept for safety/fallback)
                        if (_emulatedF64Params.Contains(param.Index))
                        {
                            AppendLine($"var {variable.Name} = f64_from_ieee754_bits(param{param.Index}[0], param{param.Index}[1]);");
                        }
                        else if (_emulatedI64Params.Contains(param.Index))
                        {
                            var emuType = TypeGenerator[GetBufferElementType(param.ParameterType)];
                            AppendLine($"var {variable.Name} = {emuType}(param{param.Index}[0], param{param.Index}[1]);");
                        }
                        else
                        {
                            AppendLine($"var {variable.Name} = param{param.Index}[0];");
                        }
                    }
                }
                else
                {
                    // Emit a `let` alias to the kernel binding so call sites of
                    // NoInlining helpers can pass the pointer as an argument
                    // (rc.16 fn-def-codegen Bug D, phase 4 — 2026-05-05).
                    //
                    // For full-word ArrayViews this is the existing behavior. For
                    // sub-word ArrayViews (`array<atomic<u32>>` storage) the
                    // earlier guard skipped emission because the inline-only sub-
                    // word LEA path emits `&param{N}[idx]` directly and didn't
                    // need the alias. With ptr-typed fn params landing in
                    // WGSLFunctionGenerator.GenerateHeaderStub, kernels need the
                    // alias variable available so it can be passed by name to
                    // helpers — emit it for sub-word too. The alias is just a
                    // pointer; if no helper consumes it, the var is harmless.
                    //
                    // Direct-param coalesce member: there is no `param{N}` binding
                    // for non-leaders (the leader emitted the shared binding under
                    // a different name). Alias the leader's binding so the variable
                    // is at least declared. The LEA path applies the per-member
                    // offset, so any LEA-based access is correct. Helper calls that
                    // pass the alias by value would lose the per-member offset; v1
                    // direct-param coalesce excludes such kernels (NoInlining helpers
                    // taking ArrayView are handled by separate fn-def codegen).
                    if (_directParamCoalesceMembership.TryGetValue(param.Index, out var dpAliasGroup))
                    {
                        AppendLine($"let {variable.Name} = &{dpAliasGroup.BindingName};");
                    }
                    else
                    {
                        AppendLine($"let {variable.Name} = &param{param.Index};");
                    }

                    if (isView && isMultiDim && (is2DView || is3DView))
                    {
                        AppendLine($"let {variable.Name}_stride = &param{param.Index}_stride;");
                    }
                }
            }
        }

        public override void GenerateCode(global::ILGPU.IR.Values.NewView value)
        {
            var target = Load(value);
            var source = Load(value.Pointer);

            // GUARD: Prevent duplicate `let` emissions when the same NewView is processed
            // multiple times (e.g., shared memory pointers in helpers inlined multiple times).
            // WGSL `let` bindings cannot be redeclared — emitting the same `let v_200 = &shared_1;`
            // twice causes a compilation error.
            // CRITICAL: Use _emittedLetBindings NOT declaredVariables — adding to declaredVariables
            // poisons Declare() and prevents var emissions for same-named variables.
            if (_emittedLetBindings.Contains(target.Name))
                return;

            // NewView result is strictly a pointer (reference) in WGSL
            string refPrefix = "";
            if (value.Pointer.Type is global::ILGPU.IR.Types.PointerType ptrType &&
                ptrType.AddressSpace == MemoryAddressSpace.Shared)
            {
                refPrefix = "&";
            }

            // Local-alloca source: when NewView wraps a function-scope alloca that
            // SetupAllocations declared as `var v_X : T`, we must take the address
            // (`&v_X`) instead of copying by value. Without this, `let v_alias = v_X`
            // produces a scalar copy and downstream `LoadElementAddress` emits
            // `&v_alias[idx]` which WGSL rejects with "cannot index type 'T'".
            // Mirrors the existing shared-memory branch above.
            if (string.IsNullOrEmpty(refPrefix)
                && _localAllocaVarNames.Contains(source.Name))
            {
                refPrefix = "&";
            }

            // We use 'let' to alias the pointer, ensuring we don't copy the array
            // Optimization: If source is already a pointer (likely), we might not need &
            // But for Shared Memory (var<workgroup> arr), it's treated as value, so we need &

            _emittedLetBindings.Add(target.Name);

            if (IsStateMachineActive)
            {
                // Hoist let declarations to function scope (VariableBuilder) so they
                // are accessible across all case blocks in the state machine.
                // Without this, the let has block scope inside a case and becomes
                // "unresolved value" in other case blocks that reference it.
                VariableBuilder.AppendLine($"    let {target.Name} = {refPrefix}{source};");
            }
            else
            {
                AppendLine($"let {target.Name} = {refPrefix}{source};");
            }
        }

        public override void GenerateCode(DynamicMemoryLengthValue value)
        {
            var target = Load(value);
            Declare(target);

            // Use the override constant for dynamic shared memory length
            // The override constant is declared as u32 but DynamicMemoryLengthValue is i32, so cast
            if (_dynamicSharedOverrides.Count > 0)
            {
                // For now, all dynamic shared allocations share the same size from SharedMemoryConfig
                // Use the first (and typically only) override constant
                var overrideName = _dynamicSharedOverrides[0].ConstantName;
                AppendLine($"{target} = i32({overrideName}); // dynamic memory length from override constant");
            }
            else
            {
                // Fallback: no dynamic shared memory overrides registered
                AppendLine($"{target} = 0; // dynamic memory length (no override available)");
            }
        }

        public override void GenerateCode(Parameter parameter) { }

        public override void GenerateCode(LoadElementAddress value)
        {
            var target = Load(value);
            var offset = Load(value.Offset);

            // When i64 emulation is active, Int64 indices become emu_i64 (vec2<u32>)
            // which cannot be used as WGSL array indices. Wrap with i64_to_i32().
            bool offsetIsEmulatedI64 = Backend.EnableI64Emulation
                && value.Offset.Resolve().BasicValueType == BasicValueType.Int64;
            string offsetExpr = offsetIsEmulatedI64 ? $"i64_to_i32({offset})" : $"{offset}";

            // A shared array viewed as 16-byte 4-lane elements (declared array<vec4<S>>): WGSLKernelFunctionGenerator.Vec4Shared.cs.
            if (TryEmitVec4SharedElementAddress(value, target, offsetExpr))
                return;

            // SubView chain walk: if value.Source resolves through one or more
            // SubViewValue nodes (`view.SubView(offset, length)`), the SubView IR
            // node aliases its source view's pointer (see WGSLCodeGenerator
            // GenerateCode(SubViewValue)) and the actual offset is accumulated
            // here at the use site. Walk the chain, accumulate every SubView's
            // offset into offsetExpr, and continue below with the UNDERLYING source,
            // so a sub-view gets exactly the handling of the view it was cut from:
            // the view's own offset slot, sub-word (byte/short/Half/FP8/FP4) packing,
            // body-struct and packed-struct fields, atomic buffers.
            // (Until 2026-10-23 this emitted `let t = &source[offset];` and returned, on the
            // assumption that a sub-view always comes from a plain 32-bit view. For a byte
            // view that indexed the packed array<atomic<u32>> WORDS with a byte index and
            // read them as plain values - "cannot assign 'atomic<u32>' to 'i32'" in
            // SpawnDev.Codecs' VP8/VP9/AV1 encoders and VP8 decoder - and it dropped the
            // view's offset slot for a kernel argument that is itself a sub-view.)
            // A view chosen at run time (select / phi of views) adds its offset variable and continues with its root.
            var effectiveSourceValue = value.Source.Resolve();
            while (true)
            {
                if (effectiveSourceValue is global::ILGPU.IR.Values.SubViewValue sv)
                {
                    offsetExpr = $"(({SubViewOffsetExpr(sv)}) + ({offsetExpr}))";
                    effectiveSourceValue = sv.Source.Resolve();
                }
                else if (_chosenViewRoots.TryGetValue(effectiveSourceValue, out var chosenRoot))
                {
                    offsetExpr = $"(({ChosenViewVar(effectiveSourceValue, "vo")}) + ({offsetExpr}))";
                    effectiveSourceValue = chosenRoot;
                }
                else if (effectiveSourceValue is AsAligned { IsViewOperation: true } alignedView)
                    effectiveSourceValue = alignedView.Source.Resolve();
                else if (effectiveSourceValue is AddressSpaceCast helperViewCast && IsHelperViewParam(StripViewCasts(helperViewCast)))
                    effectiveSourceValue = StripViewCasts(helperViewCast);
                else if (effectiveSourceValue is global::ILGPU.IR.Values.Parameter localViewParam
                    && _localViewParams.ContainsKey(localViewParam))
                {
                    // A LOCAL array passed to a helper emitted as a function (ViewHelpers.cs): index through its
                    // ptr<function, array<T, N>> parameter (the caller's array is not visible here).
                    string localIndex = OpaqueZeroIndex(value, $"(({ChosenViewVar(localViewParam, "vo")}) + ({offsetExpr}))");
                    string localPtr = Load(localViewParam).Name;
                    if (_crossBlockPointers.Contains(value))
                    {
                        _crossBlockPointerExprs[target.Name] = $"(*{localPtr})[{localIndex}]";
                        _crossBlockElementPointers.Add(target.Name);
                    }
                    AppendLine($"let {target.Name} = &(*{localPtr})[{localIndex}];");
                    return;
                }
                else break;
            }

            // --- BODY STRUCT VIEW FIELD ACCESS ---
            // When LoadElementAddress is called on a GetField result from a body struct parameter,
            // redirect to the correct per-field binding (e.g. param1_f0[offset]).
            // This handles: GetField(bodyStruct, viewFieldIdx) → LoadElementAddress(viewField, offset)
            if (effectiveSourceValue is global::ILGPU.IR.Values.GetField gf
                && gf.ObjectValue.Resolve() is global::ILGPU.IR.Values.Parameter bsParam
                && _bodyStructParams.TryGetValue(bsParam.Index, out var bsFields))
            {
                int fieldIdx = gf.FieldSpan.Index;
                if (fieldIdx < bsFields.Count && bsFields[fieldIdx].IsView)
                {
                    string bindingName = bsFields[fieldIdx].BindingName;
                    var elemType = GetBufferElementType(bsFields[fieldIdx].FieldType);
                    string fieldTypeStr = TypeGenerator[elemType];
                    
                    bool isEmuF64Field = Backend.EnableF64Emulation && fieldTypeStr == "emu_f64";
                    bool isEmuI64Field = Backend.EnableI64Emulation && (fieldTypeStr == "emu_i64" || fieldTypeStr == "emu_u64");

                    if (isEmuF64Field || isEmuI64Field)
                    {
                        _emulatedVarMappings[target.Name] = (bsParam.Index, fieldIdx, isEmuF64Field);

                        AppendIndent();
                        if (bsFields[fieldIdx].ViewOffsetSlot >= 0)
                        {
                            _bodyReferencesScalarParams = true;
                            int voSlotEmu = bsFields[fieldIdx].ViewOffsetSlot;
                            Builder.Append($"let {target.Name}_base_idx = i32(_scalar_params[{voSlotEmu}]) + i32({offsetExpr}) * 2;");
                        }
                        else
                        {
                            Builder.Append($"let {target.Name}_base_idx = i32({offsetExpr}) * 2;");
                        }
                        Builder.AppendLine();
                        
                        AppendIndent();
                        Builder.Append($"let {target.Name} = &{bindingName};");
                        Builder.AppendLine();
                        return;
                    }

                    // Check for packed struct body-struct view field
                    if (_packedStructBSFieldLayouts.TryGetValue((bsParam.Index, fieldIdx), out var bsPsLayout))
                    {
                        int psStrideU32s = bsPsLayout[0].StrideU32s;
                        AppendIndent();
                        if (bsPsLayout[0].ByteAddressed)
                        {
                            // BYTE index of the element; the view offset is in elements for such views.
                            string elemIdx = bsFields[fieldIdx].ViewOffsetSlot >= 0
                                ? $"(i32(_scalar_params[{bsFields[fieldIdx].ViewOffsetSlot}]) + i32({offsetExpr}))"
                                : $"i32({offsetExpr})";
                            if (bsFields[fieldIdx].ViewOffsetSlot >= 0) _bodyReferencesScalarParams = true;
                            Builder.Append($"let {target.Name}_base_idx = {elemIdx} * {bsPsLayout[0].ElemBytes};");
                        }
                        else if (bsFields[fieldIdx].ViewOffsetSlot >= 0)
                        {
                            _bodyReferencesScalarParams = true;
                            int voSlotBS = bsFields[fieldIdx].ViewOffsetSlot;
                            Builder.Append($"let {target.Name}_base_idx = i32(_scalar_params[{voSlotBS}]) + i32({offsetExpr}) * {psStrideU32s};");
                        }
                        else
                        {
                            Builder.Append($"let {target.Name}_base_idx = i32({offsetExpr}) * {psStrideU32s};");
                        }
                        Builder.AppendLine();
                        AppendIndent();
                        Builder.Append($"let {target.Name} = &{bindingName};");
                        Builder.AppendLine();
                        _packedStructLEAVars[target.Name] = (bindingName, bsPsLayout);
                        return;
                    }

                    // --- View offset adjustment for body struct view fields ---
                    // Body struct view fields may be sub-views with non-zero aligned offsets.
                    // The element offset is packed into _scalar_params by the runtime.
                    string adjustedOffsetExprBS = offsetExpr;
                    if (bsFields[fieldIdx].ViewOffsetSlot >= 0)
                    {
                        _bodyReferencesScalarParams = true;
                        int voSlot = bsFields[fieldIdx].ViewOffsetSlot;
                        adjustedOffsetExprBS = $"(i32(_scalar_params[{voSlot}]) + {offsetExpr})";
                    }

                    // SUB-WORD body-struct view field: backing storage is array<atomic<u32>>,
                    // a direct &binding[index] pointer is not valid for Load/Store of i8/i16/Half.
                    // Register the same way the direct view-param path does so the Load/Store
                    // codegen unpacks via shift/mask (and _f16_to_f32 for Half). This is what
                    // lets RadixSortPair<Half, int>.Key go through the Half buffer correctly:
                    // before this hook, the body-struct Half load emitted plain `*&atomic<u32>`
                    // which silently mis-decoded the value (Chrome treated it as bit-stuffed
                    // f32) and the Half radix sort produced wrong output.
                    if (elemType is PrimitiveType bsLeaPt)
                    {
                        int bsLeaElemSize = 0;
                        bool bsLeaIsFloat16 = false;
                        bool bsLeaIsBFloat16 = false;
                        bool bsLeaIsFloat8 = false;
                        bool bsLeaFloat8IsE4M3 = false;
                        bool bsLeaIsFloat4 = false;
                        bool bsLeaIsQInt4 = false;
                        switch (bsLeaPt.BasicValueType)
                        {
                            case BasicValueType.Int8: bsLeaElemSize = 1; break;
                            case BasicValueType.Int16: bsLeaElemSize = 2; break;
                            case BasicValueType.Float16:
                                if (!Backend.HasShaderF16) { bsLeaElemSize = 2; bsLeaIsFloat16 = true; }
                                break;
                            case BasicValueType.BFloat16:
                                bsLeaElemSize = 2; bsLeaIsBFloat16 = true; // always emulated
                                break;
                            case BasicValueType.Float8E4M3:
                                // FP8 is its own BasicValueType (NOT Int8) - without this case a
                                // body-struct FP8 view field (e.g. the radix sort's param0_f0 keys)
                                // stayed elemSize=0 -> raw `*&atomic<u32>` word deref instead of the
                                // 4-per-word byte extract + _e4m3_to_f32, corrupting the sort on WebGPU.
                                bsLeaElemSize = 1; bsLeaIsFloat8 = true; bsLeaFloat8IsE4M3 = true;
                                break;
                            case BasicValueType.Float8E5M2:
                                bsLeaElemSize = 1; bsLeaIsFloat8 = true; bsLeaFloat8IsE4M3 = false;
                                break;
                            case BasicValueType.Float4E2M1:
                                // FP4 is its own BasicValueType (NOT Int8) - same hazard as FP8 above:
                                // without this case a body-struct FP4 view field stayed elemSize=0 ->
                                // raw word deref instead of the 4-per-word byte extract + _e2m1_to_f32.
                                bsLeaElemSize = 1; bsLeaIsFloat4 = true;
                                break;
                            case BasicValueType.QInt4:
                                // Packed signed 4-bit (8 nibbles per atomic<u32>). Without this case a
                                // body-struct QInt4 view field (the radix sort's key views - ArrayView1D
                                // <QInt4> is itself a body struct) stayed elemSize=0 -> a plain
                                // &array<i32>[idx] LEA + element load/store instead of the 8-per-word
                                // nibble path (word=idx>>3, shift=(idx&7)*4, atomicAnd+atomicOr RMW). That
                                // is the WebGPU-only QInt4 radix mis-sort. elemSize=1 only marks sub-word;
                                // the _subWordQInt4Params tag below selects the nibble (not byte) path.
                                bsLeaElemSize = 1; bsLeaIsQInt4 = true;
                                break;
                        }
                        if (bsLeaElemSize > 0)
                        {
                            int synthIdx = (bsParam.Index + 1) * 1000 + fieldIdx;
                            // Make sure registration is in place even if the GenerateHeader path
                            // didn't reach here (defensive: register just-in-time).
                            if (!_subWordParams.ContainsKey(synthIdx))
                                _subWordParams[synthIdx] = bsLeaElemSize;
                            if (IsUnsignedBodyStructSubWordView(bsParam, fieldIdx, bsLeaPt.BasicValueType))
                                _subWordUnsignedParams.Add(synthIdx);
                            if (bsLeaIsFloat16)
                                _subWordFloat16Params.Add(synthIdx);
                            if (bsLeaIsBFloat16)
                                _subWordBFloat16Params.Add(synthIdx);
                            if (bsLeaIsFloat8)
                                _subWordFloat8Params[synthIdx] = bsLeaFloat8IsE4M3;
                            if (bsLeaIsFloat4)
                                _subWordFloat4Params.Add(synthIdx);
                            if (bsLeaIsQInt4)
                                _subWordQInt4Params.Add(synthIdx);
                            _subWordBodyStructBindingNames[synthIdx] = bindingName;
                            _subWordLEAVars[target.Name] = synthIdx;
                            // Sub-word LEA stores the i32 element index, not a pointer (matches
                            // the direct view-param path emit). The Load/Store codegen will
                            // compute the u32 word index and bit shift from this offset.
                            //
                            // Cross-block hoist (Bug D phase 7 follow-up, 2026-05-05):
                            // mirror the direct-param sub-word LEA path — when the LEA value
                            // has cross-block uses AND we're in deferred-decl mode, hoist the
                            // var decl to function scope to avoid "unresolved value 'v_X'"
                            // when the use is in a sibling WGSL block.
                            bool isCrossBlockBsSubWord = _crossBlockPointers.Contains(value)
                                && _useDeferredDeclarations;
                            if (isCrossBlockBsSubWord && declaredVariables.Add(target.Name))
                            {
                                _deferredVarDeclarations.Add($"    var {target.Name} : i32;");
                                AppendLine($"{target.Name} = {adjustedOffsetExprBS};");
                            }
                            else if (isCrossBlockBsSubWord)
                            {
                                AppendLine($"{target.Name} = {adjustedOffsetExprBS};");
                            }
                            else
                            {
                                AppendLine($"var {target.Name} : i32 = {adjustedOffsetExprBS};");
                            }
                            return;
                        }
                    }

                    if (_crossBlockPointers.Contains(value))
                    {
                        _crossBlockPointerExprs[target.Name] = $"{bindingName}[{adjustedOffsetExprBS}]";
                        _crossBlockElementPointers.Add(target.Name);
                        AppendLine($"let {target.Name} = &{bindingName}[{adjustedOffsetExprBS}];");
                    }
                    else
                    {
                        AppendLine($"let {target.Name} = &{bindingName}[{adjustedOffsetExprBS}];");
                    }
                    return;
                }
            }
            if (ResolveToParameter(effectiveSourceValue) is global::ILGPU.IR.Values.Parameter param)
            {
                int paramOffset = KernelParamOffset;
                if (param.Index >= paramOffset)
                {
                    // Direct-param coalesce member (NON-sub-word): redirect LEA to the
                    // leader's shared binding name. The runtime fills _scalar_params[voSlot]
                    // with this member's u32-element offset within the shared coalesced buffer.
                    // For SUB-WORD coalesce members (IsSubWord=true), we fall through to the
                    // existing sub-word LEA path below — _subWordBodyStructBindingNames was
                    // populated for those members in DecideCoalesceGroups so the sub-word
                    // Load/Store codegen finds the leader's binding name automatically; the
                    // adjustedOffsetExpr already includes _scalar_params[voSlot] addition.
                    // (rc.16 direct-param coalesce, 2026-05-05.)
                    if (_directParamCoalesceMembership.TryGetValue(param.Index, out var dpGroup)
                        && !dpGroup.IsSubWord)
                    {
                        _bodyReferencesScalarParams = true;
                        int dpVoSlot = _viewOffsetScalarSlots[param.Index];
                        string dpAdjustedOffsetExpr = $"(i32(_scalar_params[{dpVoSlot}]) + {offsetExpr})";

                        if (_crossBlockPointers.Contains(value))
                        {
                            _crossBlockPointerExprs[target.Name] = $"{dpGroup.BindingName}[{dpAdjustedOffsetExpr}]";
                            _crossBlockElementPointers.Add(target.Name);
                        }
                        AppendIndent();
                        Builder.Append($"let {target.Name} = &{dpGroup.BindingName}[{dpAdjustedOffsetExpr}];");
                        Builder.AppendLine();
                        return;
                    }

                    // --- View offset adjustment ---
                    // With offset=0 binding, the buffer starts at byte 0 (not sub-view start).
                    // ILGPU IR assumes LoadElementAddress addresses relative to the sub-view.
                    // The u32 padding offset from _scalar_params is added OUTSIDE the stride
                    // multiplication: base_idx = u32Offset + i * stride.
                    // This is correct because u32Offset = padding/4 (raw u32 distance from
                    // binding start to view start), independent of element or packed stride.
                    bool hasViewOffset = _viewOffsetScalarSlots.TryGetValue(param.Index, out int voSlot);
                    if (hasViewOffset) _bodyReferencesScalarParams = true;
                    string adjustedOffsetExpr = hasViewOffset
                        ? $"(i32(_scalar_params[{voSlot}]) + {offsetExpr})"
                        : offsetExpr;

                    // Check if this is an emulated 64-bit buffer
                    if (_emulatedF64Params.Contains(param.Index) || _emulatedI64Params.Contains(param.Index))
                    {
                        bool isF64 = _emulatedF64Params.Contains(param.Index);
                        // Register for Load/Store to know this needs conversion. FieldIdx=-1 means direct view param.
                        _emulatedVarMappings[target.Name] = (param.Index, -1, isF64);

                        // base_idx = u32Offset + i * 2  (u32Offset already in scalar params as padding/4)
                        AppendIndent();
                        if (hasViewOffset)
                            Builder.Append($"let {target.Name}_base_idx = i32(_scalar_params[{voSlot}]) + i32({offsetExpr}) * 2;");
                        else
                            Builder.Append($"let {target.Name}_base_idx = i32({offsetExpr}) * 2;");
                        Builder.AppendLine();
                        AppendIndent();
                        Builder.Append($"let {target.Name} = &param{param.Index};");
                        Builder.AppendLine();
                        return;
                    }

                    // Check if this is a packed struct buffer (struct with emu fields, CPU-layout packed)
                    if (_packedStructLayouts.TryGetValue(param.Index, out var psLayout))
                    {
                        int psStrideU32s = psLayout[0].StrideU32s;
                        // base_idx = u32Offset + i * stride  (u32Offset already in scalar params as padding/4)
                        AppendIndent();
                        if (psLayout[0].ByteAddressed)
                            // BYTE index of the element; the view offset is in elements for such views.
                            Builder.Append($"let {target.Name}_base_idx = {(hasViewOffset ? $"(i32(_scalar_params[{voSlot}]) + i32({offsetExpr}))" : $"i32({offsetExpr})")} * {psLayout[0].ElemBytes};");
                        else if (hasViewOffset)
                            Builder.Append($"let {target.Name}_base_idx = i32(_scalar_params[{voSlot}]) + i32({offsetExpr}) * {psStrideU32s};");
                        else
                            Builder.Append($"let {target.Name}_base_idx = i32({offsetExpr}) * {psStrideU32s};");
                        Builder.AppendLine();
                        AppendIndent();
                        Builder.Append($"let {target.Name} = &param{param.Index};");
                        Builder.AppendLine();
                        _packedStructLEAVars[target.Name] = ($"param{param.Index}", psLayout);
                        return;
                    }

                    // SUB-WORD VIEW FIX:
                    // WGSL has no 8/16-bit types — buffer is array<u32>. For sub-word views,
                    // we can't take a pointer to a sub-word within a u32 word. Instead, store the
                    // element index and extract the sub-word value in the Load codegen.
                    // Safety net: if registration was skipped (e.g. body-struct continue),
                    // detect sub-word from param type directly.
                    if (!_subWordParams.TryGetValue(param.Index, out var elemSize))
                    {
                        var leaElemType = GetBufferElementType(param.ParameterType);
                        if (leaElemType is PrimitiveType leaPt)
                        {
                            if (leaPt.BasicValueType == BasicValueType.Int8)
                                elemSize = 1;
                            else if (leaPt.BasicValueType == BasicValueType.Int16)
                                elemSize = 2;
                            else if (leaPt.BasicValueType == BasicValueType.Float16 && !Backend.HasShaderF16)
                            {
                                elemSize = 2;
                                _subWordFloat16Params.Add(param.Index);
                            }
                            else if (leaPt.BasicValueType == BasicValueType.BFloat16)
                            {
                                elemSize = 2;
                                _subWordBFloat16Params.Add(param.Index);
                            }
                            else if (leaPt.BasicValueType == BasicValueType.Float8E4M3)
                            {
                                // FP8 is its own BasicValueType (NOT Int8), so without this case
                                // the LEA stayed elemSize=0 -> a raw `*ptr` word deref instead of the
                                // 4-per-word byte extract + _e4m3_to_f32. That is the WebGPU-only FP8
                                // radix corruption: the sort read the packed u32 word as the key.
                                elemSize = 1;
                                _subWordFloat8Params[param.Index] = true;
                            }
                            else if (leaPt.BasicValueType == BasicValueType.Float8E5M2)
                            {
                                elemSize = 1;
                                _subWordFloat8Params[param.Index] = false;
                            }
                            else if (leaPt.BasicValueType == BasicValueType.Float4E2M1)
                            {
                                // FP4 is its own BasicValueType (NOT Int8); same hazard as FP8 above -
                                // without this case the LEA stayed elemSize=0 -> raw word deref instead
                                // of the 4-per-word byte extract + _e2m1_to_f32 (radix-key corruption).
                                elemSize = 1;
                                _subWordFloat4Params.Add(param.Index);
                            }
                            else if (leaPt.BasicValueType == BasicValueType.QInt4)
                            {
                                // Packed 4-bit int: TRUE 2-nibbles-per-byte (8 per word). elemSize=1
                                // makes the LEA register as sub-word (atomic<u32> binding + LEAVars);
                                // the _subWordQInt4Params tag routes Load/Store to the NIBBLE path
                                // (word=idx>>3) instead of the 4-per-word byte path.
                                elemSize = 1;
                                _subWordQInt4Params.Add(param.Index);
                            }
                            if (elemSize > 0)
                                _subWordParams[param.Index] = elemSize; // register for Load/Store
                        }
                    }
                    if (elemSize > 0)
                    {
                        _subWordLEAVars[target.Name] = param.Index;
                        // SUB-WORD LEA STORES AN i32 OFFSET, NOT A POINTER.
                        //
                        // Cross-block fix (Tuvok local.8 PMT, 2026-05-05):
                        // when the LEA result is used in a different basic block from
                        // where it's defined (added to _crossBlockPointers by
                        // HoistCrossBlockVariables), the block-local `var v_X : i32 = ...`
                        // declaration is out of scope at the use site — Tint rejects with
                        // "unresolved value 'v_X'". Hoist the var declaration to function
                        // scope (deferred-decl list) so it's visible everywhere, and emit
                        // only the assignment in the current block.
                        bool isCrossBlockSubWord = _crossBlockPointers.Contains(value)
                            && _useDeferredDeclarations;
                        AppendIndent();
                        if (isCrossBlockSubWord && declaredVariables.Add(target.Name))
                        {
                            // Pre-declare at function scope; emit assignment locally.
                            _deferredVarDeclarations.Add($"    var {target.Name} : i32;");
                            Builder.Append($"{target.Name} = {adjustedOffsetExpr};");
                        }
                        else if (isCrossBlockSubWord)
                        {
                            // Already in declaredVariables (pre-declared). Just assign.
                            Builder.Append($"{target.Name} = {adjustedOffsetExpr};");
                        }
                        else
                        {
                            // Single-block use: combined declaration + assignment.
                            // 'var : i32' (not 'let') lets the post-processing pick it up
                            // as i32 — `let` would trigger the let→var converter which
                            // inspects valueVariables.Type (ptr<...> for a LEA target) and
                            // skips the var declaration (ptr types aren't constructible),
                            // leaving v_N used without any declaration.
                            Builder.Append($"var {target.Name} : i32 = {adjustedOffsetExpr};");
                        }
                        Builder.AppendLine();
                        if (_crossBlockPointers.Contains(value))
                        {
                            // Cross-block sub-word ptr expr — must reference the actual bound
                            // identifier. For sub-word direct-param coalesce members,
                            // _subWordBodyStructBindingNames maps to the leader's BindingName;
                            // fall back to `param{N}` only when no coalesce membership exists.
                            // Defense-in-depth alongside the pre-decl above; some code paths
                            // (e.g. Load via _crossBlockPointerExprs) substitute the inline
                            // expression directly without referencing the var name.
                            string swBindRef = _subWordBodyStructBindingNames.TryGetValue(param.Index, out var swCoalBindName)
                                ? swCoalBindName : $"param{param.Index}";
                            if (_subWordFloat8Params.TryGetValue(param.Index, out var cbIsE4M3))
                            {
                                // FP8 (4 per word): the cross-block inline use is the loaded VALUE,
                                // so convert the extracted byte to f32 (matches the Load path), not
                                // the raw byte the generic elemSize==1 branch would emit.
                                var cbRaw = $"((u32({SubWordWordLoad(param.Index, swBindRef, $"(u32({target.Name}) / 4u)")}) >> ((u32({target.Name}) % 4u) * 8u)) & 0xFFu)";
                                _crossBlockPointerExprs[target.Name] = $"{(cbIsE4M3 ? "_e4m3_to_f32" : "_e5m2_to_f32")}({cbRaw})";
                            }
                            else if (_subWordFloat4Params.Contains(param.Index))
                            {
                                // FP4 (TRUE packed, 8 NIBBLES per word): cross-block inline use is the loaded
                                // VALUE - extract the nibble (word=idx>>3, shift=(idx&7)*4) and decode the
                                // E2M1 code to f32, matching the packed Load path below. (Was 4/word byte
                                // addressing from the old 1-byte FP4 storage - corrupted cross-block radix reads.)
                                var cbRaw = $"((u32({SubWordWordLoad(param.Index, swBindRef, $"(u32({target.Name}) >> 3u)")}) >> ((u32({target.Name}) & 7u) * 4u)) & 0xFu)";
                                _crossBlockPointerExprs[target.Name] = $"_e2m1_to_f32({cbRaw})";
                            }
                            else if (elemSize == 1) // byte
                                _crossBlockPointerExprs[target.Name] = $"((u32({SubWordWordLoad(param.Index, swBindRef, $"(u32({target.Name}) / 4u)")}) >> ((u32({target.Name}) % 4u) * 8u)) & 0xFFu)";
                            else // short (2 bytes)
                                _crossBlockPointerExprs[target.Name] = $"((u32({SubWordWordLoad(param.Index, swBindRef, $"(u32({target.Name}) / 2u)")}) >> ((u32({target.Name}) % 2u) * 16u)) & 0xFFFFu)";
                        }
                        return;
                    }

                    // CROSS-BLOCK POINTER FIX:
                    // If this LoadElementAddress is used in a different switch-case block,
                    // its `let v_X = &paramN[offset]` will be out of scope at the use site.
                    // Instead, register an inline expression so Load/Store can substitute it.
                    if (_crossBlockPointers.Contains(value))
                    {
                        // Register the inline array access expression
                        _crossBlockPointerExprs[target.Name] = $"param{param.Index}[{adjustedOffsetExpr}]";
                        _crossBlockElementPointers.Add(target.Name);
                        // Still emit a local declaration for same-block uses
                        AppendIndent();
                        Builder.Append($"let {target.Name} = &param{param.Index}[{adjustedOffsetExpr}];");
                        Builder.AppendLine();
                        return;
                    }

                    AppendIndent();
                    Builder.Append($"let {target.Name} = &param{param.Index}[{adjustedOffsetExpr}];");
                    Builder.AppendLine();
                    return;
                }
            }

            var sourceVal = Load(effectiveSourceValue);
            if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
            {
                var _leaKernelName = Method.Handle.Name ?? "";
                if (_leaKernelName.Contains("MultiPassScan") || _leaKernelName.Contains("SingleGroupScan"))
                    WebGPUBackend.Log($"[DIAG-LEA] Fallback LEA: target={target.Name}, source={sourceVal.Name} (type={sourceVal.Type}), IR source type={value.Source.Type}, IR source kind={value.Source.Resolve().GetType().Name}, isNewView={value.Source.Resolve() is NewView}, isPointerType={value.Source.Type.IsPointerType}");
            }

            AppendIndent();
            Builder.Append($"let {target.Name} = ");

            // POINTER DEREFERENCE LOGIC
            // If the source comes from NewView, it's a pointer (let v_3 = &v_4).
            // To access element at offset: (*ptr)[offset] -> &(*ptr)[offset] gives the address.
            // NOTE: `value.Source is NewView` doesn't pattern-match through ValueReference;
            // use `Resolve()` for the IR walk-back. The original check `is NewView` was
            // broken (always false on a ValueReference); the second condition
            // `IsPointerType` covered the common case but missed the
            // NewView-wrapping-scalarized-alloca shape, leaving WGSL with `&v[idx]`
            // on a scalar i32. Resolved version fires correctly for both shapes -
            // SetupAllocations now declares the alloca as `array<T, 1>` for
            // user-array allocations and the NewView fix above emits `&v_alloca`
            // (yielding `ptr<function, array<T, 1>>`), so `&(*v)[idx]` produces
            // the right `ptr<function, T>` for the element address.
            // A function-scope array at a non-constant index takes the opaque zero (FunctionArrayIndex: NVIDIA D3D12 driver bug).
            string arrayIndexExpr = FunctionArrayIndex(value, effectiveSourceValue, offsetExpr);
            if (effectiveSourceValue is global::ILGPU.IR.Values.NewView || effectiveSourceValue.Type.IsPointerType)
            {
                Builder.Append($"&(*{sourceVal})[{arrayIndexExpr}];");
            }
            else
            {
                Builder.Append($"&{sourceVal}[{arrayIndexExpr}];");
            }
            Builder.AppendLine();

            // If this pointer indexes a bool element in shared (workgroup) memory, the backing
            // array was remapped to array<i32,N> (WGSL forbids workgroup bool), so remember the
            // pointer and have Load/Store convert the i32 0/1 storage to/from WGSL bool. Detect
            // from the IR pointer type (address space + element) — robust regardless of whether
            // the source was the shared var directly or a NewView alias of it.
            if (value.Type is global::ILGPU.IR.Types.PointerType leaBoolPtr
                && leaBoolPtr.AddressSpace == MemoryAddressSpace.Shared
                && TypeGenerator[leaBoolPtr.ElementType] == "bool")
                _boolSharedPtrs.Add(target.Name);
        }

        public override void GenerateCode(global::ILGPU.IR.Values.Load loadVal)
        {
            if (TrySpanLoad(loadVal))
                return;
            var target = Load(loadVal);
            var source = Load(loadVal.Source);

            // Bool-remapped shared array: storage is i32 (0/1). The IR load value is usually
            // already i32 (ILGPU lowers bool memory through ints), in which case a plain
            // `target = *ptr` is correct. Only when the load's own WGSL type is `bool` do we
            // convert (`*ptr != 0i`) — otherwise we'd assign a bool to an i32 target. The
            // matching Store mirrors this.
            if (_boolSharedPtrs.Contains(source.Name) || IsBoolSharedPointer(loadVal.Source))
            {
                Declare(target);
                if (TypeGenerator[loadVal.Type] == "bool")
                    AppendLine($"{target} = (*{source}) != 0i;");
                else
                    AppendLine($"{target} = *{source};");
                return;
            }

            // A bool local loaded through an integer pointer cast (see GenerateCode(PointerCast)).
            if (_boolLocalCastPtrs.TryGetValue(source.Name, out var boolLocal))
            {
                Declare(target);
                string loadType = TypeGenerator[loadVal.Type];
                AppendLine(loadType == "bool"
                    ? $"{target} = {boolLocal};"
                    : $"{target} = select({loadType}(0), {loadType}(1), {boolLocal});");
                return;
            }

            // Special handling for loading an ArrayView parameter (which is a struct).
            // We cannot 'load' the struct from the buffer binding (which is array<T>).
            // Instead, we treat the 'loaded' value as a pointer/alias to the binding.

            // CRITICAL FIX: Only alias if the source IS the parameter node itself.
            // Do NOT alias if the source is a derived pointer (e.g. LoadElementAddress),
            // as that would prevent loading actual data values.
            // Note: loadVal.Source is a ValueReference struct. To pattern match against Value types (classes),
            // we must use .Resolve() to get the underlying Value object.
            if (loadVal.Source.Resolve() is global::ILGPU.IR.Values.Parameter param &&
                param.Type is global::ILGPU.IR.Types.ViewType)
            {
                // Verify index (skip implicit kernel index if any)
                int paramOffset = KernelParamOffset;
                if (param.Index >= paramOffset)
                {
                    // Direct-param coalesce member: redirect alias to leader's binding.
                    // For non-coalesced direct params, alias the param's own binding.
                    // (rc.16 direct-param coalesce — handle Load(Parameter ViewType) pattern.)
                    if (_directParamCoalesceMembership.TryGetValue(param.Index, out var dpLoadAliasGroup))
                    {
                        AppendLine($"let {target} = &{dpLoadAliasGroup.BindingName};");
                    }
                    else
                    {
                        AppendLine($"let {target} = &param{param.Index};");
                    }
                    return;
                }
            }

            // Check for emulated 64-bit buffer access
            if (_emulatedVarMappings.TryGetValue(source.ToString(), out var emulInfo))
            {
                // This is loading from an emulated buffer - need to read 2 u32 values and convert
                string baseIdxVar = $"{source}_base_idx";
                // If the buffer is atomic (mixed atomic + non-atomic access), use atomicLoad
                bool isAtomicBuf = IsAtomicPointer(loadVal.Source);
                string lo = isAtomicBuf
                    ? $"atomicLoad(&(*{source})[u32({baseIdxVar})])"
                    : $"(*{source})[u32({baseIdxVar})]";
                string hi = isAtomicBuf
                    ? $"atomicLoad(&(*{source})[u32({baseIdxVar}) + 1u])"
                    : $"(*{source})[u32({baseIdxVar}) + 1u]";
                if (emulInfo.IsF64)
                {
                    // emu_f64: convert IEEE 754 bits to double-float
                    Declare(target);
                    AppendLine($"{target} = f64_from_ieee754_bits({lo}, {hi});");
                }
                else
                {
                    // emu_i64: just combine two u32 into vec2<u32>
                    Declare(target);
                    AppendLine($"{target} = emu_i64({lo}, {hi});");
                }
                return;
            }

            // Check for packed struct scalar field pointer (from LoadFieldAddress on a packed struct)
            if (_packedScalarFieldPtrs.TryGetValue(source.ToString(), out var psScalarLoad))
            {
                string baseIdxVar = $"{source}_base_idx";
                string elemRef = $"(*{source})[u32({baseIdxVar})]";
                string fieldExpr = psScalarLoad.FieldInfo.ByteAddressed
                    ? ByteAddressedFieldLoad(source.ToString(), baseIdxVar, psScalarLoad.FieldInfo)
                    : PackedFieldFromWord(elemRef, psScalarLoad.FieldInfo);
                Declare(target);
                AppendLine($"{target} = {fieldExpr};");
                return;
            }

            // Check for packed struct load (struct with emu fields, stored as CPU-layout u32 array)
            if (_packedStructLEAVars.TryGetValue(source.ToString(), out var psLoadInfo))
            {
                string baseIdxVar = $"{source}_base_idx";
                Declare(target);
                for (int fi = 0; fi < psLoadInfo.Layout.Count; fi++)
                {
                    var field = psLoadInfo.Layout[fi];
                    if (field.ByteAddressed)
                    {
                        AppendLine($"{target}.field_{fi} = {ByteAddressedFieldLoad(source.ToString(), $"({baseIdxVar} + {field.ByteOffset})", field)};");
                        continue;
                    }
                    string fieldRef = $"(*{source})[u32({baseIdxVar}) + {field.U32Offset}u]";
                    string fieldRef1 = $"(*{source})[u32({baseIdxVar}) + {field.U32Offset + 1}u]";
                    string fieldExpr;
                    if (field.IsEmuF64)
                        fieldExpr = $"f64_from_ieee754_bits({fieldRef}, {fieldRef1})";
                    else if (field.IsEmuI64OrU64)
                        fieldExpr = $"{field.WgslType}({fieldRef}, {fieldRef1})";
                    else
                        fieldExpr = PackedFieldFromWord(fieldRef, field);
                    AppendLine($"{target}.field_{fi} = {fieldExpr};");
                }
                return;
            }

            // SUB-WORD VIEW FIX: Extract sub-word value from packed atomic<u32> word
            if (_subWordLEAVars.TryGetValue(source.ToString(), out var subWordParamIdx))
            {
                var idx = source.ToString();
                var elemSize = _subWordParams[subWordParamIdx];
                // Body-struct view fields use a synthetic param index whose backing
                // binding name is `param{outerN}_f{fieldIdx}`, not `param{N}`.
                string subWordBinding = _subWordBodyStructBindingNames.TryGetValue(subWordParamIdx, out var bsName)
                    ? bsName
                    : $"param{subWordParamIdx}";
                string extractExpr;
                if (_subWordQInt4Params.Contains(subWordParamIdx))
                {
                    // Packed 4-bit nibble extraction: 8 nibbles per atomic<u32> word.
                    // word = idx>>3, shift = (idx&7)*4, mask 0xF, then sign-extend (signed QInt4):
                    // values 0..7 stay, 8..15 -> -8..-1.
                    var wordIdx = $"(u32({idx}) >> 3u)";
                    var shift = $"((u32({idx}) & 7u) * 4u)";
                    var rawNib = $"((u32({SubWordWordLoad(subWordParamIdx, subWordBinding, wordIdx)}) >> {shift}) & 0xFu)";
                    extractExpr = _subWordUnsignedParams.Contains(subWordParamIdx)
                        ? $"i32({rawNib})"                                                  // QUInt4: zero-extend (0..15)
                        : $"select(i32({rawNib}), (i32({rawNib}) - 16), ({rawNib}) >= 8u)"; // QInt4: sign-extend (-8..7)
                }
                else if (_subWordFloat4Params.Contains(subWordParamIdx))
                {
                    // FP4 packed nibble extraction: 8 nibbles per atomic<u32> word (same nibble
                    // addressing as QInt4), then decode the 4-bit E2M1 code to f32.
                    var wordIdx = $"(u32({idx}) >> 3u)";
                    var shift = $"((u32({idx}) & 7u) * 4u)";
                    var rawNib = $"((u32({SubWordWordLoad(subWordParamIdx, subWordBinding, wordIdx)}) >> {shift}) & 0xFu)";
                    extractExpr = $"_e2m1_to_f32({rawNib})";
                }
                else if (elemSize == 1)
                {
                    // Byte extraction: 4 bytes per atomic<u32> word
                    var wordIdx = $"(u32({idx}) / 4u)";
                    var shift = $"((u32({idx}) % 4u) * 8u)";
                    var rawByte = $"((u32({SubWordWordLoad(subWordParamIdx, subWordBinding, wordIdx)}) >> {shift}) & 0xFFu)";
                    if (_subWordFloat8Params.TryGetValue(subWordParamIdx, out bool fp8IsE4M3))
                        // FP8: same 1-byte storage, but convert the raw byte to f32 (value computes as f32).
                        extractExpr = $"{(fp8IsE4M3 ? "_e4m3_to_f32" : "_e5m2_to_f32")}({rawByte})";
                    else if (_subWordUnsignedParams.Contains(subWordParamIdx))
                        extractExpr = $"i32({rawByte})"; // byte: zero-extend (0-255)
                    else
                        extractExpr = $"select(i32({rawByte}), (i32({rawByte}) - 256), ({rawByte}) >= 128u)"; // sbyte: sign-extend
                }
                else if (_subWordFloat16Params.Contains(subWordParamIdx))
                {
                    // Float16 extraction: 2 halves per atomic<u32> word, call _f16_to_f32 helper.
                    // Helper from WGSLEmulationLibrary.F16Functions handles all cases correctly:
                    // signed zero, denormals (flushed), normal, Inf, NaN. Previous inline code
                    // mishandled exp==0 denormals and exp==31 Inf/NaN (produced huge finites).
                    // Read-only weight/activation params are demoted to a plain array<u32> binding
                    // (IsPlainSubWord) and read with a plain indexed load - value-identical to
                    // atomicLoad on a never-atomically-written buffer, but ~220x faster at conv scale.
                    var wordIdx = $"(u32({idx}) / 2u)";
                    var shift = $"((u32({idx}) % 2u) * 16u)";
                    var wordLoad = SubWordWordLoad(subWordParamIdx, subWordBinding, wordIdx);
                    var rawExpr = $"((u32({wordLoad}) >> {shift}) & 0xFFFFu)";
                    extractExpr = $"_f16_to_f32({rawExpr})";
                }
                else if (_subWordBFloat16Params.Contains(subWordParamIdx))
                {
                    // bfloat16 extraction: 2 bf16 per atomic<u32> word, call _bf16_to_f32 helper
                    // (same 2-byte sub-word layout as Float16, different conversion).
                    var wordIdx = $"(u32({idx}) / 2u)";
                    var shift = $"((u32({idx}) % 2u) * 16u)";
                    var rawExpr = $"((u32({SubWordWordLoad(subWordParamIdx, subWordBinding, wordIdx)}) >> {shift}) & 0xFFFFu)";
                    extractExpr = $"_bf16_to_f32({rawExpr})";
                }
                else if (_subWordUnsignedParams.Contains(subWordParamIdx))
                {
                    // UInt16 extraction: 2 ushorts per atomic<u32> word, zero-extension
                    var wordIdx = $"(u32({idx}) / 2u)";
                    var shift = $"((u32({idx}) % 2u) * 16u)";
                    var rawExpr = $"((u32({SubWordWordLoad(subWordParamIdx, subWordBinding, wordIdx)}) >> {shift}) & 0xFFFFu)";
                    extractExpr = $"i32({rawExpr})"; // zero-extend: & 0xFFFF already ensures 0-65535
                }
                else
                {
                    // Int16 extraction: 2 shorts per atomic<u32> word, with sign extension
                    var wordIdx = $"(u32({idx}) / 2u)";
                    var shift = $"((u32({idx}) % 2u) * 16u)";
                    var rawExpr = $"((u32({SubWordWordLoad(subWordParamIdx, subWordBinding, wordIdx)}) >> {shift}) & 0xFFFFu)";
                    // Sign-extend: if bit 15 is set, extend to full i32 negative
                    extractExpr = $"select(i32({rawExpr}), (i32({rawExpr}) - 65536), ({rawExpr}) >= 32768u)";
                }
                if (_hoistedPrimitives.Contains(loadVal))
                    AppendLine($"{target} = {extractExpr};");
                else
                {
                    Declare(target);
                    AppendLine($"{target} = {extractExpr};");
                }
                return;
            }

            // CROSS-BLOCK POINTER FIX: Use inline expression instead of out-of-scope pointer
            if (_crossBlockPointerExprs.TryGetValue(source.ToString(), out var inlineExpr))
            {
                if (_crossBlockElementPointers.Contains(source.ToString()) && IsAtomicPointer(loadVal.Source))
                    inlineExpr = AtomicHoldsU32(loadVal.Source)
                        ? BitcastFromU32($"atomicLoad(&{inlineExpr})", target.Type)
                        : $"atomicLoad(&{inlineExpr})";
                if (_hoistedPrimitives.Contains(loadVal))
                {
                    AppendLine($"{target} = {inlineExpr};");
                }
                else
                {
                    Declare(target);
                    AppendLine($"{target} = {inlineExpr};");
                }
                return;
            }

            // Local alloca variables are WGSL 'var' value types, not pointers — no dereference.
            bool isAllocaVar = _localAllocaVarNames.Contains(source.Name);
            // Atomic buffers require atomicLoad instead of *ptr dereference.
            // When a buffer has both atomic ops (Atomic.And) and non-atomic reads,
            // the buffer is declared array<atomic<T>> and ALL reads must use atomicLoad.
            bool isAtomic = !isAllocaVar && IsAtomicPointer(loadVal.Source);
            string rhs = isAllocaVar ? $"{source}" : isAtomic
                ? (AtomicHoldsU32(loadVal.Source) ? BitcastFromU32($"atomicLoad({source})", target.Type) : $"atomicLoad({source})")
                : $"*{source}";

            // Check if we already declared this at the top
            if (_hoistedPrimitives.Contains(loadVal))
            {
                AppendLine($"{target} = {rhs};");
            }
            else
            {
                // Fallback to your stable declaration logic
                Declare(target);
                AppendLine($"{target} = {rhs};");
            }
        }

        public override void GenerateCode(global::ILGPU.IR.Values.Store storeVal)
        {
            if (TrySpanStore(storeVal))
                return;
            var address = Load(storeVal.Target);
            var val = Load(storeVal.Value);

            // Bool-remapped shared array: storage is i32 (0/1). ILGPU already lowers the bool
            // value to an i32 (0/1) before the store (e.g. `select(0,1,cond)` / `i32(1)` for
            // `true`), so a plain `*ptr = val` (i32→i32) is correct — do NOT wrap in another
            // select (that would be `select(i32,i32,i32)`, which WGSL rejects). The matching
            // Load converts the i32 storage back to a WGSL bool. We still short-circuit here so
            // the value isn't misrouted through the emulated-64/packed branches below.
            if (_boolSharedPtrs.Contains(address.Name) || IsBoolSharedPointer(storeVal.Target))
            {
                if (TypeGenerator[storeVal.Value.Type] == "bool")
                    AppendLine($"*{address} = select(0i, 1i, {val});");
                else
                    AppendLine($"*{address} = {val};");
                return;
            }

            // A bool local stored through an integer pointer cast (see GenerateCode(PointerCast)).
            if (_boolLocalCastPtrs.TryGetValue(address.Name, out var boolLocal))
            {
                AppendLine(TypeGenerator[storeVal.Value.Type] == "bool"
                    ? $"{boolLocal} = {val};"
                    : $"{boolLocal} = ({val}) != {TypeGenerator[storeVal.Value.Type]}(0);");
                return;
            }

            // Check for emulated 64-bit buffer store (Parameter arrays registered earlier)
            if (_emulatedVarMappings.TryGetValue(address.ToString(), out var emulInfo))
            {
                string baseIdxVar = $"{address}_base_idx";
                // If the buffer is atomic (mixed atomic + non-atomic access), use atomicStore
                bool isAtomicBuf = IsAtomicPointer(storeVal.Target);
                if (emulInfo.IsF64)
                {
                    // emu_f64: convert double-float back to IEEE 754 bits
                    AppendLine($"let _bits_{address} = f64_to_ieee754_bits({val});");
                    if (isAtomicBuf)
                    {
                        AppendLine($"atomicStore(&(*{address})[u32({baseIdxVar})], _bits_{address}.x);");
                        AppendLine($"atomicStore(&(*{address})[u32({baseIdxVar}) + 1u], _bits_{address}.y);");
                    }
                    else
                    {
                        AppendLine($"(*{address})[u32({baseIdxVar})] = _bits_{address}.x;");
                        AppendLine($"(*{address})[u32({baseIdxVar}) + 1u] = _bits_{address}.y;");
                    }
                }
                else
                {
                    // emu_i64: split vec2<u32> into two u32 values
                    if (isAtomicBuf)
                    {
                        AppendLine($"atomicStore(&(*{address})[u32({baseIdxVar})], {val}.x);");
                        AppendLine($"atomicStore(&(*{address})[u32({baseIdxVar}) + 1u], {val}.y);");
                    }
                    else
                    {
                        AppendLine($"(*{address})[u32({baseIdxVar})] = {val}.x;");
                        AppendLine($"(*{address})[u32({baseIdxVar}) + 1u] = {val}.y;");
                    }
                }
                return;
            }

            // Check for packed struct scalar field pointer store (from LoadFieldAddress on a packed struct)
            if (_packedScalarFieldPtrs.TryGetValue(address.ToString(), out var psScalarStore))
            {
                string baseIdxVar = $"{address}_base_idx";
                AppendLine(psScalarStore.FieldInfo.ByteAddressed
                    ? ByteAddressedFieldStore(address.ToString(), baseIdxVar, psScalarStore.FieldInfo, val.ToString())
                    : PackedFieldToWord($"(*{address})[u32({baseIdxVar})]", psScalarStore.FieldInfo, val.ToString()));
                return;
            }

            // Check for packed struct store (struct with emu fields, stored as CPU-layout u32 array)
            if (_packedStructLEAVars.TryGetValue(address.ToString(), out var psStoreInfo))
            {
                string baseIdxVar = $"{address}_base_idx";
                for (int fi = 0; fi < psStoreInfo.Layout.Count; fi++)
                {
                    var field = psStoreInfo.Layout[fi];
                    if (field.ByteAddressed)
                    {
                        AppendLine(ByteAddressedFieldStore(address.ToString(), $"({baseIdxVar} + {field.ByteOffset})", field, $"{val}.field_{fi}"));
                        continue;
                    }
                    string slotRef = $"(*{address})[u32({baseIdxVar}) + {field.U32Offset}u]";
                    string slotRef1 = $"(*{address})[u32({baseIdxVar}) + {field.U32Offset + 1}u]";
                    if (field.IsEmuF64)
                    {
                        string bitsVar = $"_ps_bits_{address}_{fi}";
                        AppendLine($"let {bitsVar} = f64_to_ieee754_bits({val}.field_{fi});");
                        AppendLine($"{slotRef} = {bitsVar}.x;");
                        AppendLine($"{slotRef1} = {bitsVar}.y;");
                    }
                    else if (field.IsEmuI64OrU64)
                    {
                        AppendLine($"{slotRef} = {val}.field_{fi}.x;");
                        AppendLine($"{slotRef1} = {val}.field_{fi}.y;");
                    }
                    else
                    {
                        AppendLine(PackedFieldToWord(slotRef, field, $"{val}.field_{fi}"));
                    }
                }
                return;
            }

            // SUB-WORD STORE: atomic read-modify-write on packed atomic<u32> word.
            // Multiple threads may target different sub-word slots in the same u32 word.
            // Non-atomic RMW causes data races (one thread's write overwrites the other's).
            // Fix: atomicAnd to clear target bits, atomicOr to set new value.
            // This is safe because each thread operates on non-overlapping bit ranges.
            if (_subWordLEAVars.TryGetValue(address.ToString(), out var storeParamIdx))
            {
                var idx = address.ToString();
                var elemSize = _subWordParams[storeParamIdx];
                // Body-struct view fields use a synthetic param index whose backing binding
                // name is `param{outerN}_f{fieldIdx}`, not `param{N}`. See _subWordBodyStructBindingNames.
                string subWordBinding = _subWordBodyStructBindingNames.TryGetValue(storeParamIdx, out var bsName)
                    ? bsName
                    : $"param{storeParamIdx}";
                if (_subWordQInt4Params.Contains(storeParamIdx))
                {
                    // Packed 4-bit nibble store: atomic RMW on atomic<u32> word (8 nibbles per word).
                    // Adjacent threads write the two nibbles of one byte concurrently, so clear+set
                    // ONLY this thread's nibble (disjoint masks compose under any interleaving).
                    var wordIdx = $"(u32({idx}) >> 3u)";
                    var shift = $"((u32({idx}) & 7u) * 4u)";
                    AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xF", shift, $"u32({val})"));
                    return;
                }
                if (_subWordFloat4Params.Contains(storeParamIdx))
                {
                    // FP4 packed nibble store: 8 nibbles per atomic<u32> word, E2M1 encode (RNE) of the
                    // f32 value. Same nibble RMW as QInt4 (clear+set only this thread's nibble);
                    // _f32_to_e2m1 is what re-narrows a widened f32 to the FP4 storage type.
                    var wordIdx = $"(u32({idx}) >> 3u)";
                    var shift = $"((u32({idx}) & 7u) * 4u)";
                    AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xF", shift, $"u32(_f32_to_e2m1({val}))"));
                    return;
                }
                if (elemSize == 1)
                {
                    // Byte store: atomic RMW on atomic<u32> word (4 bytes per word)
                    // WGSL requires explicit parenthesization for mixed-precedence operators
                    var wordIdx = $"(u32({idx}) / 4u)";
                    var shift = $"((u32({idx}) % 4u) * 8u)";
                    if (_subWordFloat8Params.TryGetValue(storeParamIdx, out bool fp8IsE4M3))
                        // FP8: convert the f32 value to the 8-bit pattern (RNE), then pack the byte.
                        AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xFF", shift, $"{(fp8IsE4M3 ? "_f32_to_e4m3" : "_f32_to_e5m2")}({val})"));
                    else if (_subWordFloat4Params.Contains(storeParamIdx))
                        // FP4: convert the f32 value to the E2M1 byte (RNE, code in low nibble), then pack.
                        // Converting through _f32_to_e2m1 (not u32(val)) is what re-narrows a widened f32
                        // to the FP4 storage type - the latent (float)fp4 -> store no-op-alias case.
                        AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xFF", shift, $"_f32_to_e2m1({val})"));
                    else
                        AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xFF", shift, $"u32({val})"));
                }
                else if (_subWordFloat16Params.Contains(storeParamIdx))
                {
                    // Float16 store: call _f32_to_f16 helper for the conversion, then pack
                    // into the atomic<u32> word via RMW. Helper from WGSLEmulationLibrary
                    // handles underflow (flush to zero), overflow (clamp exp to 31 with
                    // mantissa preserved so NaN stays NaN), and normal range. Previous
                    // inline store zeroed the mantissa on overflow, losing NaN.
                    var wordIdx = $"(u32({idx}) / 2u)";
                    var shift = $"((u32({idx}) % 2u) * 16u)";
                    AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xFFFF", shift, $"_f32_to_f16({val})"));
                }
                else if (_subWordBFloat16Params.Contains(storeParamIdx))
                {
                    // bfloat16 store: _f32_to_bf16 conversion, then pack into the atomic<u32>
                    // word via RMW (same 2-byte sub-word layout as Float16).
                    var wordIdx = $"(u32({idx}) / 2u)";
                    var shift = $"((u32({idx}) % 2u) * 16u)";
                    AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xFFFF", shift, $"_f32_to_bf16({val})"));
                }
                else // elemSize == 2, Int16/UInt16
                {
                    // Short store: atomic RMW on atomic<u32> word (2 shorts per word)
                    // WGSL requires explicit parenthesization for mixed-precedence operators
                    var wordIdx = $"(u32({idx}) / 2u)";
                    var shift = $"((u32({idx}) % 2u) * 16u)";
                    AppendLine(SubWordStore(storeParamIdx, subWordBinding, wordIdx, "0xFFFF", shift, $"u32({val})"));
                }
                return;
            }

            // CROSS-BLOCK POINTER FIX: Use inline expression instead of out-of-scope pointer
            if (_crossBlockPointerExprs.TryGetValue(address.ToString(), out var inlineExpr))
            {
                if (_crossBlockElementPointers.Contains(address.ToString()) && IsAtomicPointer(storeVal.Target))
                    AppendLine($"atomicStore(&{inlineExpr}, {AtomicStoreValue(storeVal.Target, val)});");
                else
                    AppendLine($"{inlineExpr} = {val};");
                return;
            }

            // Local alloca variables are WGSL 'var' value types, not pointers — no dereference.
            if (_localAllocaVarNames.Contains(address.Name))
                AppendLine($"{address} = {val};");
            else if (IsAtomicPointer(storeVal.Target))
                AppendLine($"atomicStore({address}, {AtomicStoreValue(storeVal.Target, val)});");
            else
                AppendLine($"*{address} = {val};");
        }

        public override void GenerateCode(global::ILGPU.IR.Values.GenericAtomic value)
        {
            string ptrStr = Load(value.Target).ToString();

            if (_emulatedVarMappings.TryGetValue(ptrStr, out var emulInfo))
            {
                 var target = Load(value);
                 var val = Load(value.Value);
                 Declare(target);

                 string valWgslType = TypeGenerator[value.Value.Type];
                 
                 string prefix = valWgslType switch
                 {
                     "emu_f64" => "f64",
                     "emu_u64" => "u64",
                     "emu_i64" => value.IsUnsigned ? "u64" : "i64",
                     _ => value.IsUnsigned ? "u64" : "i64"
                 };

                 string emuOp = value.Kind switch
                 {
                     global::ILGPU.IR.Values.AtomicKind.Max => $"{prefix}_max",
                     global::ILGPU.IR.Values.AtomicKind.Min => $"{prefix}_min",
                     global::ILGPU.IR.Values.AtomicKind.Add => $"{prefix}_add",
                     global::ILGPU.IR.Values.AtomicKind.Exchange => null,
                     _ => $"{prefix}_add"
                 };

                 string baseIdxVar = $"{ptrStr}_base_idx";

                 if (emuOp != null)
                 {
                     string oldVar = $"_emu64_old_{target.Name}";
                     if (valWgslType == "emu_f64")
                     {
                         // f64 atomics: stored as two u32 words (IEEE-754 bits).
                         // Min/Max/Exchange/Add all need spinlock (both words must be consistent).
                         bool needsF64Lock = value.Kind == global::ILGPU.IR.Values.AtomicKind.Min
                             || value.Kind == global::ILGPU.IR.Values.AtomicKind.Max
                             || value.Kind == global::ILGPU.IR.Values.AtomicKind.Exchange
                             || value.Kind == global::ILGPU.IR.Values.AtomicKind.Add;
                         if (needsF64Lock)
                         {
                             var lockKeyF64 = (emulInfo.ParamIndex, emulInfo.FieldIdx);
                             if (!_lockBufferNames.TryGetValue(lockKeyF64, out var lockNameF64))
                                 throw new System.InvalidOperationException($"No lock buffer for param{emulInfo.ParamIndex} field{emulInfo.FieldIdx} - ScanForAtomicUsage should have detected f64 {value.Kind}");
                             string lockIdxF64 = $"u32({baseIdxVar}) / 2u";
                             string oldLoF64 = $"_sl_old_lo_{target.Name}";
                             string oldHiF64 = $"_sl_old_hi_{target.Name}";

                             AppendLine($"// f64 {value.Kind}: spinlock on {lockNameF64}");
                             AppendLine($"loop {{");
                             PushIndent();
                             AppendLine($"let _sl_cas_{target.Name} = atomicCompareExchangeWeak(&{lockNameF64}[{lockIdxF64}], 0u, 1u);");
                             AppendLine($"if (_sl_cas_{target.Name}.exchanged) {{");
                             PushIndent();
                             // Critical section: read raw bits, convert to f64, compare, write if needed
                             AppendLine($"let {oldLoF64} = atomicLoad(&(*{ptrStr})[u32({baseIdxVar})]);");
                             AppendLine($"let {oldHiF64} = atomicLoad(&(*{ptrStr})[u32({baseIdxVar}) + 1u]);");
                             AppendLine($"let _sl_old_f64_{target.Name} = f64_from_ieee754_bits({oldLoF64}, {oldHiF64});");
                             if (value.Kind == global::ILGPU.IR.Values.AtomicKind.Exchange)
                             {
                                 string ieeeBitsExch = $"_sl_ieee_{target.Name}";
                                 AppendLine($"let {ieeeBitsExch} = f64_to_ieee754_bits({val});");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar})], {ieeeBitsExch}.x);");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {ieeeBitsExch}.y);");
                             }
                             else if (value.Kind == global::ILGPU.IR.Values.AtomicKind.Add)
                             {
                                 // Add: compute new = f64_add(old, val), store unconditionally
                                 string ieeeBitsNew = $"_sl_ieee_{target.Name}";
                                 AppendLine($"let _sl_new_f64_{target.Name} = f64_add(_sl_old_f64_{target.Name}, {val});");
                                 AppendLine($"let {ieeeBitsNew} = f64_to_ieee754_bits(_sl_new_f64_{target.Name});");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar})], {ieeeBitsNew}.x);");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {ieeeBitsNew}.y);");
                             }
                             else
                             {
                                 // Min/Max: compare using f64 emulation, conditionally write
                                 string cmpFnF64 = value.Kind == global::ILGPU.IR.Values.AtomicKind.Max ? "f64_gt" : "f64_lt";
                                 AppendLine($"if ({cmpFnF64}({val}, _sl_old_f64_{target.Name})) {{");
                                 PushIndent();
                                 string ieeeBitsNew = $"_sl_ieee_{target.Name}";
                                 AppendLine($"let {ieeeBitsNew} = f64_to_ieee754_bits({val});");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar})], {ieeeBitsNew}.x);");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {ieeeBitsNew}.y);");
                                 PopIndent();
                                 AppendLine($"}}");
                             }
                             AppendLine($"{target} = _sl_old_f64_{target.Name};");
                             AppendLine($"atomicStore(&{lockNameF64}[{lockIdxF64}], 0u);");
                             AppendLine($"break;");
                             PopIndent();
                             AppendLine($"}}");
                             PopIndent();
                             AppendLine($"}}");
                         }
                     }
                     else
                     {
                         // emu_i64 / emu_u64
                         // Check if this is a bitwise op (And/Or/Xor) - these can use
                         // independent i32 atomics on lo/hi halves (no carry between halves)
                         bool isBitwiseOp = value.Kind == global::ILGPU.IR.Values.AtomicKind.And
                             || value.Kind == global::ILGPU.IR.Values.AtomicKind.Or
                             || value.Kind == global::ILGPU.IR.Values.AtomicKind.Xor;

                         if (isBitwiseOp)
                         {
                             // Bitwise atomics on emulated i64: two independent i32 atomics
                             // No carry between halves - each bit is independent
                             string atomicOp = value.Kind switch
                             {
                                 global::ILGPU.IR.Values.AtomicKind.And => "atomicAnd",
                                 global::ILGPU.IR.Values.AtomicKind.Or => "atomicOr",
                                 global::ILGPU.IR.Values.AtomicKind.Xor => "atomicXor",
                                 _ => "atomicAnd" // unreachable
                             };
                             string oldLoVar = $"_emu64_old_lo_{target.Name}";
                             string oldHiVar = $"_emu64_old_hi_{target.Name}";
                             AppendLine($"let {oldLoVar} = {atomicOp}(&(*{ptrStr})[u32({baseIdxVar})], {val}.x);");
                             AppendLine($"let {oldHiVar} = {atomicOp}(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {val}.y);");
                             AppendLine($"{target} = {valWgslType}({oldLoVar}, {oldHiVar});");
                         }
                         else if (value.Kind == global::ILGPU.IR.Values.AtomicKind.Add)
                         {
                             // i64 atomicAdd: lock-free CAS loop on lo half + atomicAdd on hi half.
                             // CAS on lo serializes low-half updates. atomicAdd on hi is commutative,
                             // so concurrent carries produce the correct result regardless of order.
                             string oldLoVar = $"_emu64_old_lo_{target.Name}";
                             string newLoVar = $"_emu64_new_lo_{target.Name}";
                             string carryVar = $"_emu64_carry_{target.Name}";
                             string casResVar = $"_emu64_cas_{target.Name}";
                             AppendLine($"// i64 atomicAdd: CAS-lo + atomicAdd-hi (lock-free)");
                             AppendLine($"var {oldLoVar} = atomicLoad(&(*{ptrStr})[u32({baseIdxVar})]);");
                             AppendLine($"loop {{");
                             PushIndent();
                             AppendLine($"let {newLoVar} = {oldLoVar} + {val}.x;");
                             AppendLine($"let {carryVar} = select(0u, 1u, {newLoVar} < {oldLoVar});");
                             AppendLine($"let {casResVar} = atomicCompareExchangeWeak(&(*{ptrStr})[u32({baseIdxVar})], {oldLoVar}, {newLoVar});");
                             AppendLine($"if ({casResVar}.exchanged) {{");
                             PushIndent();
                             AppendLine($"let _old_hi_{target.Name} = atomicAdd(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {val}.y + {carryVar});");
                             AppendLine($"{target} = {valWgslType}({oldLoVar}, _old_hi_{target.Name});");
                             AppendLine($"break;");
                             PopIndent();
                             AppendLine($"}}");
                             AppendLine($"{oldLoVar} = {casResVar}.old_value;");
                             PopIndent();
                             AppendLine($"}}");
                         }
                         else
                         {
                             // i64 Min/Max/Exchange: spinlock on companion lock buffer.
                             // Both halves must be read/written atomically. A per-element
                             // spinlock serializes access to the i64 value.
                             var lockKey = (emulInfo.ParamIndex, emulInfo.FieldIdx);
                             if (!_lockBufferNames.TryGetValue(lockKey, out var lockName))
                                 throw new System.InvalidOperationException($"No lock buffer for param{emulInfo.ParamIndex} field{emulInfo.FieldIdx} - ScanForAtomicUsage should have detected i64 {value.Kind}");
                             string lockIdx = $"u32({baseIdxVar}) / 2u"; // one lock per i64 element (2 u32s)
                             string oldLoVar2 = $"_sl_old_lo_{target.Name}";
                             string oldHiVar2 = $"_sl_old_hi_{target.Name}";
                             string prefix2 = valWgslType == "emu_u64" || value.IsUnsigned ? "u64" : "i64";

                             AppendLine($"// i64 {value.Kind}: spinlock on {lockName}");
                             AppendLine($"loop {{");
                             PushIndent();
                             AppendLine($"let _sl_cas_{target.Name} = atomicCompareExchangeWeak(&{lockName}[{lockIdx}], 0u, 1u);");
                             AppendLine($"if (_sl_cas_{target.Name}.exchanged) {{");
                             PushIndent();
                             // Critical section: read both halves, compute, write if needed
                             AppendLine($"let {oldLoVar2} = atomicLoad(&(*{ptrStr})[u32({baseIdxVar})]);");
                             AppendLine($"let {oldHiVar2} = atomicLoad(&(*{ptrStr})[u32({baseIdxVar}) + 1u]);");
                             AppendLine($"let _sl_old_{target.Name} = {valWgslType}({oldLoVar2}, {oldHiVar2});");
                             if (value.Kind == global::ILGPU.IR.Values.AtomicKind.Exchange)
                             {
                                 // Exchange: unconditionally write new value
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar})], {val}.x);");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {val}.y);");
                             }
                             else
                             {
                                 // Min/Max: compare and conditionally write
                                 string cmpFn = value.Kind == global::ILGPU.IR.Values.AtomicKind.Max
                                     ? $"{prefix2}_gt" : $"{prefix2}_lt";
                                 AppendLine($"if ({cmpFn}({val}, _sl_old_{target.Name})) {{");
                                 PushIndent();
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar})], {val}.x);");
                                 AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {val}.y);");
                                 PopIndent();
                                 AppendLine($"}}");
                             }
                             AppendLine($"{target} = _sl_old_{target.Name};");
                             // Release lock
                             AppendLine($"atomicStore(&{lockName}[{lockIdx}], 0u);");
                             AppendLine($"break;");
                             PopIndent();
                             AppendLine($"}}");
                             PopIndent();
                             AppendLine($"}}");
                         }
                     }
                 }
                 else
                 {
                     // Exchange on i64/f64: uses the same spinlock pattern
                     var lockKey2 = (emulInfo.ParamIndex, emulInfo.FieldIdx);
                     if (!_lockBufferNames.TryGetValue(lockKey2, out var lockName2))
                         throw new System.InvalidOperationException($"No lock buffer for param{emulInfo.ParamIndex} field{emulInfo.FieldIdx} - ScanForAtomicUsage should have detected i64 Exchange");
                     string lockIdx2 = $"u32({baseIdxVar}) / 2u";
                     string oldLoVar3 = $"_sl_old_lo_{target.Name}";
                     string oldHiVar3 = $"_sl_old_hi_{target.Name}";

                     AppendLine($"// i64 Exchange: spinlock on {lockName2}");
                     AppendLine($"loop {{");
                     PushIndent();
                     AppendLine($"let _sl_cas_{target.Name} = atomicCompareExchangeWeak(&{lockName2}[{lockIdx2}], 0u, 1u);");
                     AppendLine($"if (_sl_cas_{target.Name}.exchanged) {{");
                     PushIndent();
                     AppendLine($"let {oldLoVar3} = atomicLoad(&(*{ptrStr})[u32({baseIdxVar})]);");
                     AppendLine($"let {oldHiVar3} = atomicLoad(&(*{ptrStr})[u32({baseIdxVar}) + 1u]);");
                     AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar})], {val}.x);");
                     AppendLine($"atomicStore(&(*{ptrStr})[u32({baseIdxVar}) + 1u], {val}.y);");
                     AppendLine($"{target} = {valWgslType}({oldLoVar3}, {oldHiVar3});");
                     AppendLine($"atomicStore(&{lockName2}[{lockIdx2}], 0u);");
                     AppendLine($"break;");
                     PopIndent();
                     AppendLine($"}}");
                     PopIndent();
                     AppendLine($"}}");
                 }
                 return;
            }
            
            base.GenerateCode(value);
        }



        public override void GenerateCode(BinaryArithmeticValue value)
        {
            var target = Load(value);
            var left = Load(value.Left);
            var right = Load(value.Right);
            string prefix = GetPrefix(value);

            // Check if this is an emulated 64-bit operation
            var leftType = TypeGenerator[value.Left.Type];
            var rightType = TypeGenerator[value.Right.Type];
            bool isEmulatedF64 = Backend.EnableF64Emulation && (leftType == "emu_f64" || rightType == "emu_f64");
            bool isEmulatedI64 = Backend.EnableI64Emulation && (leftType == "emu_i64" || leftType == "emu_u64" || rightType == "emu_i64" || rightType == "emu_u64");
            
            // Fallback: check BasicValueType when emulation options are enabled.
            // TypeGenerator may not return "emu_i64" for IR intermediate values (e.g., reduce accumulators).
            if (!isEmulatedF64 && !isEmulatedI64)
            {
                if (Backend.EnableI64Emulation && value.BasicValueType == BasicValueType.Int64)
                {
                    isEmulatedI64 = true;
                    leftType = value.IsUnsigned ? "emu_u64" : "emu_i64";
                }
                else if (Backend.EnableF64Emulation && value.BasicValueType == BasicValueType.Float64)
                {
                    isEmulatedF64 = true;
                    leftType = "emu_f64";
                }
            }

            if (isEmulatedF64)
            {
                // Use emu_f64 emulation functions
                string? emulFunc = value.Kind switch
                {
                    BinaryArithmeticKind.Add => "f64_add",
                    BinaryArithmeticKind.Sub => "f64_sub",
                    BinaryArithmeticKind.Mul => "f64_mul",
                    BinaryArithmeticKind.Div => "f64_div",
                    BinaryArithmeticKind.Min => "f64_min",
                    BinaryArithmeticKind.Max => "f64_max",
                    BinaryArithmeticKind.Rem => "f64_rem",
                    BinaryArithmeticKind.PowF => "f64_pow",
                    BinaryArithmeticKind.Atan2F => "f64_atan2",
                    BinaryArithmeticKind.CopySignF => "f64_copysign",
                    _ => null
                };

                if (emulFunc != null)
                {
                    AppendLine($"{prefix}{target} = {emulFunc}({left}, {right});");
                    return;
                }
                // Fall through to standard ops for unsupported kinds
            }

            if (isEmulatedI64)
            {
                // both operands widened from 32 bits: a 32 x 32 -> 64 multiply (TryWideningMultiplyExpr)
                if (TryWideningMultiplyExpr(value) is string wideningMultiply)
                {
                    AppendLine($"{prefix}{target} = {wideningMultiply};");
                    return;
                }
                // Use emu_i64 emulation functions
                // NOTE: TypeGenerator returns "emu_i64" for BOTH long AND ulong, because ILGPU's
                // BasicValueType enum has no UInt64 member (only Int64). Signedness is tracked
                // by the arithmetic type, so we must also check value.IsUnsigned.
                bool isUnsigned = leftType == "emu_u64" || rightType == "emu_u64" || value.IsUnsigned;
                string? emulFunc = value.Kind switch
                {
                    BinaryArithmeticKind.Add => "i64_add",
                    BinaryArithmeticKind.Sub => "i64_sub",
                    BinaryArithmeticKind.Mul => isUnsigned ? "u64_mul" : "i64_mul",
                    // `/` and `%` on the vec2<u32> divided the two words independently
                    BinaryArithmeticKind.Div => isUnsigned ? "u64_div" : "i64_div",
                    BinaryArithmeticKind.Rem => isUnsigned ? "u64_rem" : "i64_rem",
                    BinaryArithmeticKind.And => "i64_and",
                    BinaryArithmeticKind.Or => "i64_or",
                    BinaryArithmeticKind.Xor => "i64_xor",
                    BinaryArithmeticKind.Shl => "i64_shl",
                    BinaryArithmeticKind.Shr => isUnsigned ? "u64_shr" : "i64_shr",
                    BinaryArithmeticKind.Min => isUnsigned ? "u64_min" : "i64_min",
                    BinaryArithmeticKind.Max => isUnsigned ? "u64_max" : "i64_max",
                    _ => null
                };

                if (emulFunc != null)
                {
                    if (value.Kind == BinaryArithmeticKind.Shl || value.Kind == BinaryArithmeticKind.Shr)
                    {
                        // Shift amount should be u32
                        AppendLine($"{prefix}{target} = {ConstantEmulatedShiftOrCall(emulFunc, left.ToString(), value.Right, right.ToString())};");
                    }
                    else
                    {
                        AppendLine($"{prefix}{target} = {emulFunc}({left}, {right});");
                    }
                    return;
                }
                // Fall through to standard ops for unsupported kinds
            }

            // Standard (non-emulated) path
            if (value.Kind == BinaryArithmeticKind.PowF)
            {
                // WGSL pow(x, y) is undefined for x < 0 and returns NaN.
                // Runtime-safe guard: always use pow(abs(x), y), then apply sign
                // correction for odd integer exponents. Uses abs(y) % 2.0 instead of
                // y % 2.0 because WGSL % is IEEE remainder (can be negative for neg y)
                // while we need the "is odd" test to work for negative exponents too.
                // Matches the WebGL GLSLCodeGenerator fix (rc.21, mod(y,2.0)>=1 path).
                AppendLine($"{prefix}{target} = pow(abs({left}), {right}) * select(1.0, -1.0, ({left} < 0.0) && ((abs({right}) % 2.0) >= 1.0));");
                return;
            }
            if (value.Kind == BinaryArithmeticKind.Min || value.Kind == BinaryArithmeticKind.Max || value.Kind == BinaryArithmeticKind.Atan2F)
            {
                string func = value.Kind switch
                {
                    BinaryArithmeticKind.Min => "min",
                    BinaryArithmeticKind.Max => "max",
                    BinaryArithmeticKind.Atan2F => "atan2",
                    _ => "min"
                };
                // For unsigned integer min/max, WGSL's min()/max() are type-overloaded:
                // min(i32, i32) is signed, min(u32, u32) is unsigned.
                // When ILGPU flags the operation as unsigned, bitcast operands to u32
                // and the result back to i32.
                if (value.IsUnsigned && value.BasicValueType == BasicValueType.Int32
                    && (value.Kind == BinaryArithmeticKind.Min || value.Kind == BinaryArithmeticKind.Max))
                {
                    AppendLine($"{prefix}{target} = bitcast<i32>({func}(bitcast<u32>({left}), bitcast<u32>({right})));");
                }
                else
                {
                    AppendLine($"{prefix}{target} = {func}({left}, {right});");
                }
                return;
            }

            // BinaryLogF: log(left) / log(right)
            if (value.Kind == BinaryArithmeticKind.BinaryLogF)
            {
                AppendLine($"{prefix}{target} = {BinaryLogExpression(value, left.ToString(), right.ToString())};");
                return;
            }

            // CopySign: WGSL has no copysign built-in.
            if (value.Kind == BinaryArithmeticKind.CopySignF)
            {
                AppendLine($"{prefix}{target} = {CopySignExpression(left.ToString(), right.ToString())};");
                return;
            }

            // When AND/OR/XOR operates on bool (Int1) operands, WGSL returns bool.
            // If the IR result type is Int32, we must convert: select(0, 1, bool_expr)
            if ((value.Kind == BinaryArithmeticKind.And ||
                 value.Kind == BinaryArithmeticKind.Or ||
                 value.Kind == BinaryArithmeticKind.Xor) &&
                value.Left.BasicValueType == BasicValueType.Int1 &&
                value.Right.BasicValueType == BasicValueType.Int1 &&
                value.BasicValueType != BasicValueType.Int1)
            {
                // WGSL has no `^` on bool: XOR of two bools is `!=`
                var boolOp = value.Kind == BinaryArithmeticKind.Xor ? "!=" : GetArithmeticOp(value.Kind);
                AppendLine($"{prefix}{target} = select(0, 1, {left} {boolOp} {right});");
                return;
            }

            // WGSL has no `^` on bool: XOR of two bools is `!=` (naga: "ExclusiveOr can't work with Bool"; SpawnDev.Codecs'
            // VP9 ParseBlock emitted as a function, 2026-11-09)
            var op = value.Kind == BinaryArithmeticKind.Xor
                && value.Left.BasicValueType == BasicValueType.Int1 && value.Right.BasicValueType == BasicValueType.Int1
                ? "!="
                : GetArithmeticOp(value.Kind);

            if (value.Kind == BinaryArithmeticKind.Shl || value.Kind == BinaryArithmeticKind.Shr)
            {
                // WGSL `i32 >> u32` is arithmetic (sign-extending) shift; `i32 << u32`
                // pushing into the sign bit can also trigger validator UB. ILGPU stores
                // uint as i32 (BasicValueType has no UInt32). For unsigned shift right,
                // we MUST bitcast through u32 to get logical (zero-fill) shift; otherwise
                // a high-bit-set uint like 0x80000000 shifts to 0xFFFF0000 instead of
                // 0x00010000 — silently wrong.
                //
                // Tuvok's OpusRangeDecoderGpu_DecodeBitLogP_LogP15Mixed surfaced this on
                // 2026-05-04: post-Init Normalize, libopus state.Rng = 0x80000000, then
                // `s = r >> 15` returned 0xFFFF0000, flipping the first-bit decode result.
                //
                // For Shl, always cast through u32 to avoid signed-shift UB on high bits.
                bool isInt32 = value.Left.BasicValueType == BasicValueType.Int32;
                if (isInt32 && (value.IsUnsigned || value.Kind == BinaryArithmeticKind.Shl))
                {
                    AppendLine($"{prefix}{target} = bitcast<i32>(bitcast<u32>({left}) {op} u32({right}));");
                }
                else
                {
                    AppendLine($"{prefix}{target} = {left} {op} u32({right});");
                }
            }
            else if ((value.Kind == BinaryArithmeticKind.Div || value.Kind == BinaryArithmeticKind.Rem)
                && value.IsUnsigned
                && value.Left.BasicValueType == BasicValueType.Int32
                && !leftType.StartsWith("vec") && !rightType.StartsWith("vec"))
            {
                // Same bitcast pattern as Shr. WGSL `i32 / i32` and `i32 % i32` are
                // SIGNED div/rem; for high-bit-set i32-as-uint operands they produce
                // the wrong result. Tuvok's `OpusRangeDecoderGpu_DecodeUint_*` on
                // WebGPU 2026-05-04: post-Init `state.Rng = 0x80000000` divided by
                // `ft = 6u` should give `0x15555555` (unsigned), not `0xEAAAAAAB`
                // (signed two's complement). Bitcast through u32 fixes both Div and
                // Rem for any high-bit-set uint operand.
                AppendLine($"{prefix}{target} = bitcast<i32>(bitcast<u32>({left}) {op} bitcast<u32>({right}));");
            }
            else if (value.Kind == BinaryArithmeticKind.Div && leftType == "f32" && rightType == "f32" && CorrectlyRoundedF32)
            {
                // correctly rounded, as .NET (WGSL allows 2.5 ulp; WGSLEmulationLibrary.F32CorrectlyRoundedFunctions)
                AppendLine($"{prefix}{target} = _f32_div_rn({left}, {right});");
            }
            else if (value.Kind == BinaryArithmeticKind.Div && leftType == "f16" && rightType == "f16" && CorrectlyRoundedF32)
            {
                // native f16 division is not correctly rounded (1,160 of 4,096 quotients 1 ulp off .NET); .NET divides in
                // float and rounds, which equals the correctly rounded f16 quotient (24 >= 2 * 11 + 2 bits)
                AppendLine($"{prefix}{target} = f16(_f32_div_rn(f32({left}), f32({right})));");
            }
            else
                AppendLine($"{prefix}{target} = {left} {op} {right};");
        }


        /// <summary>
        /// Assigns every phi of <paramref name="targetBlock"/> its operand for the edge from
        /// <paramref name="sourceBlock"/> - as ONE parallel copy (EmitPhiCopies), so a loop that
        /// rotates its loop-carried values does not read a phi this edge already overwrote.
        /// </summary>
        private void PushPhiValues(BasicBlock targetBlock, BasicBlock sourceBlock)
        {
            var copies = new List<(Variable Target, Variable Source)>();
            var viewCopies = new List<(string Target, string Source)>();
            foreach (var value in targetBlock)
            {
                if (value.Value is PhiValue phi)
                {
                    var targetVar = Load(phi);
                    bool chosenView = _chosenViewRoots.ContainsKey(phi);
                    if (!chosenView)
                        Declare(targetVar); // Ensure phi var is declared (Allocate doesn't call Declare)
                    bool matched = false;
                    // PhiValue in ILGPU implements a collection of (SourceBlock, Value) pairs
                    for (int i = 0; i < phi.Count; i++)
                    {
                        if (phi.Sources[i] == sourceBlock)
                        {
                            if (!chosenView || !TryAddChosenViewPhiCopies(phi, phi[i], viewCopies))
                                copies.Add((targetVar, Load(phi[i])));
                            matched = true;
                        }
                    }
                    if (WebGPU.Backend.WebGPUBackend.VerboseLogging && !matched)
                    {
                        var allSources = new List<string>();
                        for (int i = 0; i < phi.Count; i++)
                            allSources.Add($"B{phi.Sources[i].Id}");
                        WebGPUBackend.Log($"[DIAG-PHI] WARNING: No match for phi {targetVar} in B{targetBlock.Id} from source B{sourceBlock.Id}. Phi sources: [{string.Join(", ", allSources)}]");
                    }
                }
            }
            EmitPhiCopies(copies, viewCopies, LoopEntryGuards(sourceBlock, targetBlock));
        }

        /// <inheritdoc/>
        protected override string? LoopEntryZero(Method body) => _emittingHelperFunction ? base.LoopEntryZero(body) : "(group_id.x >> 31u)";

        /// <summary>
        /// Pushes PHI values transitively through intermediate blocks that sit between
        /// a loop break point and the final merge/exit block.
        ///
        /// When ILGPU generates IR for a loop body break (e.g., from C# `hitT = t; steps = i; break;`),
        /// it may insert intermediate basic blocks between the break source and the final merge
        /// block. These intermediate blocks have unconditional branches and PHI nodes that
        /// carry the assigned values forward.
        ///
        /// CRITICAL: This method must NOT add blocks to the visited set or emit code for them.
        /// The exit/merge blocks will be emitted by GenerateStructuredCodeRecursive AFTER the
        /// loop construct. If we mark them visited here, the post-loop code (conditionals, stores)
        /// will never be generated, causing the "grey screen" bug.
        /// </summary>
        private void PushPhiValuesTransitive(BasicBlock exitTarget, BasicBlock sourceBlock,
            Loops<ReversePostOrder, Forwards>.Node currentLoop, HashSet<BasicBlock> visited)
        {
            // Push any PHIs in the immediate exit target
            PushPhiValues(exitTarget, sourceBlock);

            // Follow the chain of unconditional branches through intermediate blocks.
            // Only push PHI values — do NOT emit code or mark blocks as visited.
            // The post-loop blocks will be emitted naturally after the loop construct.
            //
            // IMPORTANT: Stop when we reach a block outside the current loop's PARENT.
            // For nested loops, the break clause must NOT push PHI values for ancestor
            // loop headers — those PHIs reference increment variables that haven't been
            // computed yet (they're in code blocks after the child loop). The ancestor
            // PHIs will be pushed by the natural code flow after the loop construct.
            var current = exitTarget;
            int maxDepth = 8; // Safety limit
            for (int depth = 0; depth < maxDepth; depth++)
            {
                if (current.Terminator is global::ILGPU.IR.Values.UnconditionalBranch uBranch)
                {
                    var nextBlock = uBranch.Target;
                    // Stop if nextBlock is outside the current loop — its PHIs belong
                    // to an ancestor loop and will be handled by post-loop code emission.
                    if (!currentLoop.Contains(nextBlock))
                        break;
                    PushPhiValues(nextBlock, current);
                    current = nextBlock;
                }
                else
                {
                    break; // Not an unconditional branch, stop tracing
                }
            }
        }
        public override void GenerateCode(UnconditionalBranch branch)
        {
            // 1. Move Phi data (v_11 = v_19, etc.)
            PushPhiValues(branch.Target, branch.BasicBlock);

            // 2. Force the State Machine transition
            var targetIndex = GetBlockIndex(branch.Target);
            AppendIndent();
            Builder.AppendLine($"current_block = {targetIndex};");

            // Must emit control flow to reach the state machine loop header.
            // Without this, code inside nested loops (for/while) falls through
            // instead of transitioning to the target block. This was the root
            // cause of 'return' inside for-loops not exiting the kernel.
            //
            // For barrier kernels: use 'continue' to reach the barrier at the
            // loop header (uniform control flow requirement).
            // For non-barrier kernels: 'continue' is also correct and safe.
            AppendIndent();
            Builder.AppendLine("continue;");
        }
        private new void GenerateCodeInternal()
        {
            // Optimization for single-block (Linear)
            if (Method.Blocks.Count == 1)
            {
                GenerateBlockCode(Method.Blocks.First());
                return;
            }

            // Structured Control Flow (Acyclic Multi-block)
            if (_loops.Count == 0)
            {
                _visitedBlocks.Clear();
                GenerateStructuredCode(Method.EntryBlock, null);
                return;
            }

            // Fallback: State Machine (Cyclic)
            // Note: Barriers inside loops will likely fail validation or execution uniformity quirks
            foreach (var block in Method.Blocks)
            {
                AppendIndent();
                Builder.AppendLine($"case {GetBlockIndex(block)}: {{");
                PushIndent();

                GenerateBlockCode(block);

                PopIndent();
                AppendIndent();
                Builder.AppendLine("}");
            }
        }

        private HashSet<BasicBlock> _visitedBlocks = new HashSet<BasicBlock>();

        private void GenerateBlockCode(BasicBlock block)
        {
            foreach (var value in block)
            {
                if (value.Value is TerminatorValue) continue;

                this.GenerateCodeFor(value.Value);
            }

            // Handle terminator explicitly ONLY if we are in state machine or single block
            // For structured code, the recursion handles branching logic, but we might need to emit 'return'
            if (!(_loops.Count == 0 && Method.Blocks.Count > 1))
            {
                // State Machine / Single Block
                if (block.Terminator is UnconditionalBranch ub) GenerateCode(ub);
                else if (block.Terminator is IfBranch ib) GenerateCode(ib);
                else if (block.Terminator is SwitchBranch sb) GenerateCode(sb); // Add Switch support
                else if (block.Terminator is ReturnTerminator rt2) GenerateCode(rt2);
                else if (block.Terminator != null) this.GenerateCodeFor(block.Terminator);
            }
        }

        private void GenerateStructuredCode(BasicBlock current, BasicBlock? stop)
        {
            if (current == null || current == stop || _visitedBlocks.Contains(current)) return;
            _visitedBlocks.Add(current);

            // 1. Emit instructions (excluding terminator)
            GenerateBlockCode(current);

            // 2. Handle Control Flow
            var terminator = current.Terminator;

            if (terminator is UnconditionalBranch ub)
            {
                // Linear flow -> Recurse to target
                PushPhiValues(ub.Target, current);
                GenerateStructuredCode(ub.Target, stop);
            }
            else if (terminator is IfBranch ib)
            {
                // Divergence point
                var trueTarget = ib.TrueTarget;
                var falseTarget = ib.FalseTarget;
                var merge = _postDominators.GetImmediateDominator(current);

                // Resolve Phi nodes for outgoing branches
                PushPhiValues(trueTarget, current);

                // SHORT-CIRCUIT FIX: Save visited state before true branch so that
                // blocks visited during the true path can be re-visited by the false
                // path. This is essential for || short-circuit patterns where both
                // branches converge on a shared body block (e.g. if (a || b) { body }).
                var visitedBeforeTrueBranch = new HashSet<BasicBlock>(_visitedBlocks);

                var cond = Load(ib.Condition);
                AppendLine($"if ({cond}) {{");
                PushIndent();
                GenerateStructuredCode(trueTarget, merge);
                PopIndent();
                AppendLine("} else {");
                PushIndent();
                PushPhiValues(falseTarget, current);
                // Restore visited state: remove blocks that were only visited during
                // the true branch, so the false branch can reach shared targets.
                _visitedBlocks.IntersectWith(visitedBeforeTrueBranch);
                GenerateStructuredCode(falseTarget, merge);
                PopIndent();
                AppendLine("}");

                // Continue from merge point
                if (merge != null && merge != stop)
                {
                    GenerateStructuredCode(merge, stop);
                }
            }
            else if (terminator is SwitchBranch sb)
            {
                // Switch support for structured flow
                var selector = Load(sb.Condition);
                AppendLine($"switch ({selector}) {{");

                var merge = _postDominators.GetImmediateDominator(current);

                for (int i = 0; i < sb.NumCasesWithoutDefault; i++)
                {
                    AppendLine($"case {i}: {{");
                    PushIndent();
                    PushPhiValues(sb.GetCaseTarget(i), current);
                    GenerateStructuredCode(sb.GetCaseTarget(i), merge);
                    AppendLine("break;");
                    PopIndent();
                    AppendLine("}");
                }

                AppendLine("default: {");
                PushIndent();
                PushPhiValues(sb.DefaultBlock, current);
                GenerateStructuredCode(sb.DefaultBlock, merge);
                AppendLine("break;");
                PopIndent();
                AppendLine("}");
                AppendLine("}");

                if (merge != null && merge != stop)
                    GenerateStructuredCode(merge, stop);
            }
            else if (terminator is ReturnTerminator rt)
            {
                // Already handled in GenerateBlockCode for the return statement itself
            }
        }
        public override void GenerateCode(IfBranch branch)
        {
            var condition = Load(branch.Condition);
            var trueIndex = GetBlockIndex(branch.TrueTarget);
            var falseIndex = GetBlockIndex(branch.FalseTarget);

            AppendIndent();
            Builder.AppendLine($"if ({condition}) {{");
            PushIndent();
            PushPhiValues(branch.TrueTarget, branch.BasicBlock);
            AppendIndent();
            Builder.AppendLine($"current_block = {trueIndex};");
            PopIndent();

            AppendIndent();
            Builder.AppendLine("} else {");
            PushIndent();
            PushPhiValues(branch.FalseTarget, branch.BasicBlock);
            AppendIndent();
            Builder.AppendLine($"current_block = {falseIndex};");
            PopIndent();

            AppendIndent();
            Builder.AppendLine("}");
            // Note: NO continue; here — same rationale as UnconditionalBranch.
            // Control flows to after the switch where barriers are placed.
        }
        // 3. Handles 'return' to exit the kernel
        public override void GenerateCode(ReturnTerminator returnTerminator)
        {
            // For kernels WITH barriers, we can't use 'return;' directly because it
            // would skip the workgroupBarrier() after the switch, violating WGSL's
            // uniform control flow. Use current_block = -1 + continue to jump back
            // to the loop header where the exit check handles termination.
            //
            // For kernels WITHOUT barriers (the common case), 'return;' is safe and
            // correct. The previous approach of just setting current_block = -1
            // without break/continue/return caused execution to fall through to
            // subsequent code in the same block (e.g., return inside a for loop
            // would continue past the loop to code that should be unreachable).
            bool hasBarriers = _usesBarriers;

            if (hasBarriers && _loops.Count > 0 && Method.Blocks.Count > 1)
            {
                // Barrier kernel: signal exit, continue to loop header for barrier-safe exit
                AppendLine("current_block = -1;");
                AppendLine("continue;");
            }
            else
            {
                // No barriers or single block: direct return is safe
                AppendLine("return;");
            }
        }

        public override void GenerateCode(CompareValue value)
        {
            var target = Load(value);
            var left = Load(value.Left);
            var right = Load(value.Right);
            var op = GetCompareOp(value.Kind);

            string prefix = GetPrefix(value);

            // Fix: Handle Vector vs Scalar comparison (e.g. vec2 >= i32)
            string leftType = TypeGenerator[value.Left.Type];
            string rightType = TypeGenerator[value.Right.Type];

            // Check for emulated 64-bit compare
            bool isEmulatedF64 = Backend.EnableF64Emulation && (leftType == "emu_f64" || rightType == "emu_f64");
            bool isEmulatedI64 = Backend.EnableI64Emulation && (leftType == "emu_i64" || leftType == "emu_u64" || rightType == "emu_i64" || rightType == "emu_u64");

            if (isEmulatedF64)
            {
                string? emulFunc = value.Kind switch
                {
                    CompareKind.LessThan => "f64_lt",
                    CompareKind.LessEqual => "f64_le",
                    CompareKind.GreaterThan => "f64_gt",
                    CompareKind.GreaterEqual => "f64_ge",
                    CompareKind.Equal => "f64_eq",
                    CompareKind.NotEqual => "f64_ne",
                    _ => null
                };

                if (emulFunc != null)
                {
                    // IEEE 754 unordered compare: NaN operand forces result TRUE
                    // (except NotEqual which is already TRUE for NaN under ordered).
                    // ILGPU's IR negation pass rewrites `clt + brfalse` as
                    // `cge + brtrue` and toggles UnsignedOrUnordered to keep the
                    // semantics. Backends that ignore the flag set bits for NaN
                    // (DoubleNaNComparisonTest 2026-04-29).
                    if (value.IsUnsignedOrUnordered && value.Kind != CompareKind.NotEqual)
                    {
                        AppendLine(
                            $"{prefix}{target} = (f64_is_nan({left}) || f64_is_nan({right})) || {emulFunc}({left}, {right});");
                    }
                    else
                    {
                        AppendLine($"{prefix}{target} = {emulFunc}({left}, {right});");
                    }
                    return;
                }
            }

            if (isEmulatedI64)
            {
                // NOTE: TypeGenerator returns "emu_i64" for BOTH long AND ulong, because ILGPU's
                // BasicValueType enum has no UInt64 member. Must also check value.IsUnsignedOrUnordered.
                bool isUnsigned = leftType == "emu_u64" || rightType == "emu_u64" || value.IsUnsignedOrUnordered;
                string? emulFunc = value.Kind switch
                {
                    CompareKind.LessThan => isUnsigned ? "u64_lt" : "i64_lt",
                    CompareKind.LessEqual => isUnsigned ? "u64_le" : "i64_le",
                    CompareKind.GreaterThan => isUnsigned ? "u64_gt" : "i64_gt",
                    CompareKind.GreaterEqual => isUnsigned ? "u64_ge" : "i64_ge",
                    CompareKind.Equal => "i64_eq",
                    CompareKind.NotEqual => "i64_ne",
                    _ => null
                };

                if (emulFunc != null)
                {
                    AppendLine($"{prefix}{target} = {emulFunc}({left}, {right});");
                    return;
                }
            }

            // Standard comparison:
            bool leftIsVec = leftType.StartsWith("vec");
            bool rightIsVec = rightType.StartsWith("vec");

            // For unsigned integer comparisons, WGSL operators are type-sensitive:
            // i32 < i32 is signed, u32 < u32 is unsigned.
            // When ILGPU flags the comparison as unsigned, bitcast operands to u32.
            bool needsUnsignedCast = value.IsUnsignedOrUnordered
                && value.Left.BasicValueType == BasicValueType.Int32
                && !leftIsVec && !rightIsVec
                && value.Kind != CompareKind.Equal
                && value.Kind != CompareKind.NotEqual;

            bool isFloatScalar = (value.Left.BasicValueType == BasicValueType.Float32
                    || value.Left.BasicValueType == BasicValueType.Float16)
                && !leftIsVec && !rightIsVec;

            // Three cases for f32 NaN safety:
            //   1. Unordered LT/LE/GT/GE: emit `is_nan(l) || is_nan(r) || (l op r)`
            //      to force TRUE for NaN. Required because ILGPU's IR negates
            //      `clt+brfalse` to `cge+brtrue [Unordered]`.
            //   2. Equal/NotEqual on f32 (ordered or unordered): Tint / Chrome
            //      WGSL backend has a long-standing bug where bit-identical NaN
            //      operands compare equal. Always apply explicit NaN guard for
            //      IEEE-strict semantics. Equal returns FALSE for NaN, NotEqual
            //      returns TRUE.
            // Diagnosed against FloatNaNComparisonTest 2026-04-29.
            bool isNativeFloatUnordered = isFloatScalar && value.IsUnsignedOrUnordered
                && value.Kind != CompareKind.NotEqual
                && value.Kind != CompareKind.Equal;
            bool isNativeFloatEqualLike = isFloatScalar
                && (value.Kind == CompareKind.Equal || value.Kind == CompareKind.NotEqual);

            if (needsUnsignedCast)
            {
                AppendLine($"{prefix}{target} = bitcast<u32>({left}) {op} bitcast<u32>({right});");
            }
            else if (isNativeFloatUnordered)
            {
                // IEEE 754 NaN bit pattern: exponent all 1s AND mantissa nonzero.
                // Bit-pattern detect (`val != val` may be optimised away by the
                // shader compiler; bitcast survives optimisation).
                string LIsNaN = WGSLCodeGenerator.WgslIsNaNExprPublic($"{left}", leftType);
                string RIsNaN = WGSLCodeGenerator.WgslIsNaNExprPublic($"{right}", rightType);
                AppendLine($"{prefix}{target} = ({LIsNaN} || {RIsNaN} || ({left} {op} {right}));");
            }
            else if (isNativeFloatEqualLike)
            {
                // Equal: IEEE result is FALSE for NaN regardless of ordered or
                // unordered. NotEqual: IEEE result is TRUE for NaN regardless.
                // Tint compares NaN bit patterns directly so explicit NaN guard
                // is required for both flag states.
                string LIsNaN = WGSLCodeGenerator.WgslIsNaNExprPublic($"{left}", leftType);
                string RIsNaN = WGSLCodeGenerator.WgslIsNaNExprPublic($"{right}", rightType);
                if (value.Kind == CompareKind.Equal)
                    AppendLine($"{prefix}{target} = (!({LIsNaN}) && !({RIsNaN}) && ({left} == {right}));");
                else // NotEqual
                    AppendLine($"{prefix}{target} = ({LIsNaN} || {RIsNaN} || ({left} != {right}));");
            }
            else if (leftIsVec && !rightIsVec)
            {
                // vec op scalar -> all(vec op vec(scalar))
                // Use vector type of the vector operand to splat the scalar
                AppendLine($"{prefix}{target} = all({left} {op} {leftType}({right}));");
            }
            else if (!leftIsVec && rightIsVec)
            {
                // scalar op vec -> all(vec(scalar) op vec)
                AppendLine($"{prefix}{target} = all({rightType}({left}) {op} {right});");
            }
            else
            {
                AppendLine($"{prefix}{target} = {left} {op} {right};");
            }
        }
        public override void GenerateCode(global::ILGPU.IR.Values.PointerCast value)
        {
            var src = Load(value.Value);
            if (_boolSharedPtrs.Contains(src.Name))
            {
                // Alias the cast result directly to the source pointer rather than emitting
                // the base `v_target = v_source; // ptrCast`. WGSL pointers are not
                // var-declarable (Declare() skips ptr types), so that assignment targets an
                // undeclared value ("unresolved value 'v_N'") and the shader fails to compile.
                // Aliasing avoids the bogus declaration AND carries the bool-remapped-shared
                // tag straight through to the eventual Load/Store (which convert i32 0/1 ↔ bool).
                valueVariables[value] = src;
                return;
            }
            // A `ref bool` LOCAL reached through a byte pointer (IL keeps a bool as a byte: `ref bool` through an
            // inlined helper casts the bool alloca's pointer to an Int8 pointer and stores i32 0/1 through it). The
            // local is a WGSL `var v : bool`; the base emitted `v_cast = v_local; // ptrCast` (an undeclared variable
            // holding the VALUE, then `*v_cast = ...`, "no definition in scope"; SpawnDev.Codecs SnappyDecompressorGpu
            // ReadElement(.., ref bool isCopy, ..)). Loads and stores through the cast convert to and from the bool.
            if (_localAllocaVarNames.Contains(src.Name)
                && value.SourceElementType is PrimitiveType { BasicValueType: BasicValueType.Int1 }
                && value.TargetElementType is PrimitiveType targetPrim && targetPrim.BasicValueType != BasicValueType.Int1)
            {
                _boolLocalCastPtrs[Load(value).Name] = src.Name;
                return;
            }
            base.GenerateCode(value);
        }

        /// <summary>True for the element types a WGSL binding packs several of into one u32 word.</summary>
        private static bool IsSubWordElement(BasicValueType type) =>
            type == BasicValueType.Int8 || type == BasicValueType.Int16 || type == BasicValueType.Float16
            || type == BasicValueType.BFloat16 || type == BasicValueType.Float8E4M3 || type == BasicValueType.Float8E5M2;

        private HashSet<int>? _lengthReadParams;

        /// <summary>
        /// Adds every kernel view parameter that is, as a WHOLE, one of the views <paramref name="view"/> is chosen from at run time (a
        /// select or phi of views): the length of the chosen view is that parameter's. Without it the arm's length was arrayLength(), which
        /// counts the padding below a view that does not start on a multiple of 256 bytes.
        /// </summary>
        private void AddWholeParameterArms(Value view, HashSet<int> parameters, HashSet<Value> visited)
        {
            view = StripViewCasts(view);
            if (!visited.Add(view)) return;
            if (view is global::ILGPU.IR.Values.Predicate pred)
            {
                AddWholeParameterArms(pred.TrueValue, parameters, visited);
                AddWholeParameterArms(pred.FalseValue, parameters, visited);
            }
            else if (view is PhiValue phi)
            {
                foreach (var node in phi.Nodes)
                    AddWholeParameterArms(node.Resolve(), parameters, visited);
            }
            else if (view is global::ILGPU.IR.Values.Parameter param && visited.Count > 1)
                parameters.Add(param.Index);
        }

        /// <summary>True when the kernel reads the length of kernel view parameter <paramref name="paramIndex"/> itself.</summary>
        private bool ParamLengthIsRead(int paramIndex)
        {
            if (_lengthReadParams == null)
            {
                _lengthReadParams = new HashSet<int>();
                foreach (var block in Method.Blocks)
                    foreach (var entry in block)
                    {
                        if (entry.Value is global::ILGPU.IR.Values.GetViewLength gvl)
                        {
                            if (ResolveToParameter(gvl.View) is global::ILGPU.IR.Values.Parameter p)
                                _lengthReadParams.Add(p.Index);
                            AddWholeParameterArms(gvl.View, _lengthReadParams, new HashSet<Value>());
                        }
                        // A helper emitted per binding tuple reads the length of the view it was passed: the WHOLE
                        // parameter when the argument is the parameter itself (a sub-view argument passes its own length).
                        if (entry.Value is MethodCall call && WGSLFunctionGenerator.IsMonomorphizedViewHelper(call.Target))
                        {
                            var lengthTypes = HelperViewLengthTypes(call.Target);
                            for (int i = 0; i < call.Count && i < call.Target.Parameters.Count; i++)
                                if (lengthTypes.ContainsKey(call.Target.Parameters[i]))
                                {
                                    if (ResolveToParameter(call[i].Resolve()) is global::ILGPU.IR.Values.Parameter ap)
                                        _lengthReadParams.Add(ap.Index);
                                    AddWholeParameterArms(call[i], _lengthReadParams, new HashSet<Value>());
                                }
                        }
                    }
            }
            return _lengthReadParams.Contains(paramIndex);
        }

        /// <summary>A pointer cast of a bool local to an integer pointer -> the bool local's variable name.</summary>
        private readonly Dictionary<string, string> _boolLocalCastPtrs = new(StringComparer.Ordinal);

        public override void GenerateCode(AddressSpaceCast value)
        {
            // When the source is a kernel-side local alloca, the kernel emits
            // it as `var v_X : i32;` (a function-scope value, not a pointer).
            // To produce a real WGSL pointer for the cast target — needed when
            // the cast feeds a fn-def call expecting `ptr<function, T>` — we
            // must take the address with `&v_X`.
            //
            // Earlier shape was `let v_target = &v_source;` (one extra `let`
            // per cast). For Tuvok's iDCT 16x16 with 32 helper calls × 16
            // ref-int outputs = 512 addrSpaceCast emissions, this added ~50KB
            // of WGSL and pushed Tint validator past the 30s timeout for
            // ZeroCoefficients. Now: alias the cast result directly to the
            // expression `&v_source` and let the call emit pick it up inline.
            // No separate `let` line per cast → 50KB saved per kernel.
            var source = Load(value.Value);
            // Bool-remapped shared pointer: alias the cast result to the source pointer (same
            // reasoning as the PointerCast override) so we neither emit a bogus undeclared-pointer
            // assignment nor lose the bool-remapped-shared tag the Load/Store rely on.
            if (_boolSharedPtrs.Contains(source.Name))
            {
                valueVariables[value] = source;
                return;
            }
            if (value.Type is AddressSpaceType
                && _localAllocaVarNames.Contains(source.Name))
            {
                var ptrType = TypeGenerator[value.Type];
                if (ptrType.StartsWith("ptr<"))
                {
                    valueVariables[value] = new Variable($"&{source}", ptrType);
                    return;
                }
            }
            // A VIEW of a function-scope alloca (LocalMemory.Allocate -> NewView, emitted `let v_view = &v_arr;`)
            // cast to the generic address space: alias the cast to the alloca array itself so element access
            // emits `&v_arr[i]`. The base path below Declare()s the target with TypeGenerator[ViewType] - the
            // ELEMENT type - and assigns the pointer to it: `var v_c : f32; v_c = v_view;`, which Tint rejects
            // ("cannot assign 'ptr<function, array<f32, 42>, read_write>' to 'f32'"). Found by SpawnScene's
            // GpuEpipolarRansac; regression test HelperCodegen_AddressParams_LocalMemoryViews_ManyCallSites.
            if (value.Value.Resolve() is global::ILGPU.IR.Values.NewView localView)
            {
                var basePtr = Load(localView.Pointer);
                if (_localAllocaVarNames.Contains(basePtr.Name))
                {
                    valueVariables[value] = basePtr;
                    return;
                }
                // The same for a view of a SHARED alloca (SharedMemory.Allocate, emitted `let v_view = &shared_N;`):
                // the base path assigned the workgroup pointer to an element-typed var (`var v_c : i32; v_c = v_view;`,
                // "cannot assign 'ptr<workgroup, array<i32, 16>, read_write>' to 'i32'"), so a shared array passed to
                // an inlined helper taking ArrayView<T> did not compile. Alias the cast to the view's pointer.
                if (localView.Pointer.Resolve() is global::ILGPU.IR.Values.Alloca { AddressSpace: global::ILGPU.IR.MemoryAddressSpace.Shared })
                {
                    valueVariables[value] = source;
                    return;
                }
            }
            // Fall through to base for non-alloca / non-ptr cases.
            base.GenerateCode(value);
        }

        public override void GenerateCode(ConvertValue value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            string prefix = GetPrefix(value);
            AppendLine($"{prefix}{target} = {BuildConvertExpression(value, source)};");
        }

        public override void GenerateCode(global::ILGPU.IR.Values.GetField value)
        {
            // 1. Safety check: If this is a kernel index component (X, Y, Z) 
            // already hoisted in SetupIndexVariables, skip it.
            if (_hoistedIndexFields.Contains(value)) return;

            // 1b. Body struct field access: redirect to the per-field variable.
            // When a body struct parameter (e.g. ReductionImplementation) is accessed,
            // we redirect GetField to the individual field variable created in SetupParameterBindings.
            if (value.ObjectValue.Resolve() is global::ILGPU.IR.Values.Parameter bodyParam
                && _bodyStructParams.ContainsKey(bodyParam.Index))
            {
                int fieldIdx = value.FieldSpan.Index;
                if (_bodyStructFieldVars.TryGetValue((bodyParam.Index, fieldIdx), out var fieldVarName)
                    && fieldIdx < _bodyStructParams[bodyParam.Index].Count)
                {
                    var fieldInfo = _bodyStructParams[bodyParam.Index][fieldIdx];

                    if (fieldInfo.IsView)
                    {
                        // View field: the fieldVarName is a pointer (&param1_f0).
                        // WGSL does NOT support assigning pointers to 'var' variables — only 'let' bindings.
                        // If this GetField result was hoisted (declared as 'var v_28 : i32'), we CANNOT
                        // assign a pointer to it. This would cause a WGSL validation error.
                        // Instead, skip the assignment — the 'var v_28' stays at 0 (unused placeholder).
                        // The actual buffer access is handled by LoadElementAddress, which detects
                        // body struct view field accesses through the IR chain and uses param{N}_f{M}[idx]
                        // directly, without needing the v_28 intermediate variable.
                        if (!_hoistedPrimitives.Contains(value))
                        {
                            var target = Load(value);
                            AppendLine($"let {target} = {fieldVarName};");
                        }
                        // If hoisted: skip the assignment to avoid pointer→i32 type error.
                        return;
                    }
                    else
                    {
                        // Scalar or metadata field: the fieldVarName is a value (i32, etc.).
                        // Safe to assign to a hoisted var.
                        var target = Load(value);
                        string prefix = _hoistedPrimitives.Contains(value) ? "" : "let ";
                        AppendLine($"{prefix}{target} = {fieldVarName};");
                        return;
                    }
                }
            }

            // 2. Identify if the object being accessed is DIRECTLY a Parameter (likely an ArrayView)
            // CRITICAL: Use Resolve() NOT ResolveToParameter() here. ResolveToParameter walks
            // through Load→LEA→GetField chains and would resolve a struct loaded from a
            // decomposed view buffer back to the original parameter. That causes
            // GetField(loadedStruct, 0) to emit &param0[0] instead of v_173.field_0.
            if (value.ObjectValue.Resolve() is global::ILGPU.IR.Values.Parameter param)
            {
                int paramOffset = KernelParamOffset;
                if (param.Index >= paramOffset)
                {
                    IsMultiDim(param, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);

                    if (isView)
                    {
                        var target = Load(value);
                        var rawType = UnwrapType(param.ParameterType);

                        // ROBUST TYPE DETECTION
                        string typeName = param.ParameterType.ToString();

                        if (rawType is global::ILGPU.IR.Types.StructureType st)
                        {


                            // Field 0 is always the actual pointer to the data.
                            // Direct-param coalesce member (NON-sub-word): redirect to the shared
                            // binding + per-member offset slot. Field-0 access on a coalesce member
                            // returns the pointer to THIS member's data within the shared array.
                            // Sub-word coalesce members fall through to the default emit (which
                            // would reference an undeclared `param{N}` and surface as a clear
                            // WGSL compile error if a kernel ever tries to take field-0 of a
                            // sub-word coalesce member — sub-word access patterns go through LEA,
                            // not field-0, so this should not trip in practice).
                            if (value.FieldSpan.Index == 0)
                            {
                                if (_directParamCoalesceMembership.TryGetValue(param.Index, out var dpFld0Group)
                                    && !dpFld0Group.IsSubWord)
                                {
                                    int dpFld0VoSlot = _viewOffsetScalarSlots[param.Index];
                                    _bodyReferencesScalarParams = true;
                                    AppendLine($"let {target} = &{dpFld0Group.BindingName}[i32(_scalar_params[{dpFld0VoSlot}])];");
                                    return;
                                }
                                AppendLine($"let {target} = &param{param.Index}[0];");
                                return;
                            }

                            // Metadata handling (Length and Strides)
                            if (isMultiDim && rawType is StructureType st1)
                            {
                                // Direct-param coalesce member: arrayLength on the SHARED binding
                                // returns the sum of all members' u32 counts (wrong for view.Length
                                // queries on a coalesce member, but compiles cleanly). v1 doesn't
                                // allocate a per-member count slot; tracked for v2.
                                string totalLen = $"i32(arrayLength(&{(_directParamCoalesceMembership.TryGetValue(param.Index, out var dpLenMdGroup) ? dpLenMdGroup.BindingName : $"param{param.Index}")}))";
                                // For packed struct params, arrayLength() returns u32 count — divide by stride
                                if (_packedStructLayouts.TryGetValue(param.Index, out var psLenLayout2))
                                {
                                    int psStride2 = psLenLayout2[0].StrideU32s;
                                    totalLen = psLenLayout2[0].ByteAddressed
                                        ? $"({totalLen} * 4 / {psLenLayout2[0].ElemBytes})"
                                        : $"({totalLen} / {psStride2})";
                                }
                                // For sub-word params, arrayLength() returns atomic<u32> count
                                if (_subWordParams.TryGetValue(param.Index, out var swMdElemSize))
                                {
                                    int elemsPerWord2 = 4 / swMdElemSize;
                                    totalLen = $"({totalLen} * {elemsPerWord2})";
                                }

                                // Check hoisting to prevent shadowing
                                string prefix = _hoistedPrimitives.Contains(value) ? "" : "let ";

                                // Helper: wrap i32 expression with i64_from_i32 when target expects emu_i64
                                var targetWgslType = TypeGenerator[value.Type];
                                bool needsI64Wrap = Backend.EnableI64Emulation &&
                                    (targetWgslType == "emu_i64" || targetWgslType == "emu_u64");
                                string WrapI32(string expr) => needsI64Wrap ? $"i64_from_i32({expr})" : expr;

                                if (is3DView)
                                {
                                    var width = $"param{param.Index}_stride[0]";
                                    var height = $"param{param.Index}_stride[1]";
                                    var depth = $"param{param.Index}_stride[2]";

                                    // Flattened Access:
                                    // 1: Width
                                    // 2: Height
                                    // 3: Depth
                                    // 4: StrideY (Width)
                                    // 5: StrideZ (Width*Height)

                                    switch (value.FieldSpan.Index)
                                    {
                                        case 1: AppendLine($"{prefix}{target} = {WrapI32(width)};"); return;
                                        case 2: AppendLine($"{prefix}{target} = {WrapI32(height)};"); return;
                                        case 3: AppendLine($"{prefix}{target} = {WrapI32(depth)};"); return;
                                        case 4: AppendLine($"{prefix}{target} = {WrapI32(width)};"); return;
                                        case 5: AppendLine($"{prefix}{target} = {WrapI32($"{width} * {height}")};"); return;
                                    }
                                }
                                else if (is2DView)
                                {
                                    var width = $"param{param.Index}_stride[0]";
                                    var height = $"param{param.Index}_stride[1]";

                                    // Flattened Access:
                                    // 1: Width
                                    // 2: Height
                                    // 3: StrideY (Width)

                                    switch (value.FieldSpan.Index)
                                    {
                                        case 1: AppendLine($"{prefix}{target} = {WrapI32(width)};"); return;
                                        case 2: AppendLine($"{prefix}{target} = {WrapI32(height)};"); return;
                                        case 3: AppendLine($"{prefix}{target} = {WrapI32(width)};"); return;
                                    }
                                }
                                else if (is1DView)
                                {
                                    // For 1D, we verify if mapped to standard structure
                                    // 1D ArrayView is (View, Index, Length) or (View, Length)?
                                    // If base View, it has (Buffer, Index, Length).
                                    // Usually accessed: Field 2 (Length).

                                    switch (value.FieldSpan.Index)
                                    {
                                        case 1:
                                        {
                                            // Index/Offset: read from packed scalars if a view offset slot exists.
                                            // The runtime packs the element offset (contiguous.Index) at this slot
                                            // so sub-views correctly offset array accesses.
                                            if (_viewOffsetScalarSlots.TryGetValue(param.Index, out int viewOffSlot))
                                            {
                                                _bodyReferencesScalarParams = true;
                                                AppendLine($"{prefix}{target} = i32(_scalar_params[{viewOffSlot}]);");
                                            }
                                            else
                                                AppendLine($"{prefix}{target} = {WrapI32("0")};");
                                            return;
                                        }
                                        case 2: AppendLine($"{prefix}{target} = {WrapI32(totalLen)};"); return; // Length
                                    }
                                }

                                // Fallback for unknown length access
                                AppendLine($"{prefix}{target} = {WrapI32(totalLen)};");
                                return;
                            }
                        }
                    }
                }
            }

            // 3. Special handling for Kernel Index Parameter (X, Y components)
            if (ResolveToParameter(value.ObjectValue) is global::ILGPU.IR.Values.Parameter kernelParam)
            {
                int paramOffset = KernelParamOffset;
                if (kernelParam.Index < paramOffset)
                {
                    var target = Load(value);
                    var source = Load(value.ObjectValue);
                    string prefix = _hoistedPrimitives.Contains(value) ? "" : "let ";

                    if (EntryPoint.IndexType == IndexType.Index2D)
                    {
                        // Standard: Field 0 is X, Field 1 is Y
                        string comp = value.FieldSpan.Index == 0 ? "x" : "y";
                        AppendLine($"{prefix}{target} = {source}.{comp};");
                        return;
                    }
                    else if (EntryPoint.IndexType == IndexType.Index3D)
                    {
                        string comp = value.FieldSpan.Index == 0 ? "x" : (value.FieldSpan.Index == 1 ? "y" : "z");
                        AppendLine($"{prefix}{target} = {source}.{comp};");
                        return;
                    }
                    else if (EntryPoint.IndexType == IndexType.Index1D)
                    {
                        if (value.FieldSpan.Index == 0) AppendLine($"{prefix}{target} = {source};");
                        else AppendLine($"{prefix}{target} = 0;");
                        return;
                    }
                }
            }

            // 4. Standard Field Access (not a View or Kernel Index)
            var standardTarget = Load(value);
            var standardSource = Load(value.ObjectValue);

            // Check hoisting for the final result
            string finalPrefix = _hoistedPrimitives.Contains(value) ? "" : "let ";

            if (value.Type.IsPointerType)
            {
                AppendLine($"{finalPrefix}{standardTarget} = &({standardSource}).field_{value.FieldSpan.Index};");
            }
            else
            {
                // WGSL supports vector/struct swizzles/access
                // If source is a vec2/vec3 and we want field 0/1, use x/y/z
                // BUT ILGPU IR 'Index2D' is a struct, so it might be treating it as such
                // If we forced Index2D to be vec2<i32>, we need .x/.y access.
                // However, standard structs use struct members.
                // WE MUST CHECK TYPE.

                string fieldAccess = $".field_{value.FieldSpan.Index}";

                // Heuristic: a vector-typed source accesses lanes by swizzle, not struct
                // members. Covers Index2D/3D (vec2/vec3<i32>) and AsAligned16-forced
                // vec4<f32> struct elements (the 128-bit vectorized GEMM load - a struct's
                // field_0..3 map to .x/.y/.z/.w on the vec4).
                var typeStr = TypeGenerator[value.ObjectValue.Type];
                if (typeStr.StartsWith("vec2") || typeStr.StartsWith("vec3") || typeStr.StartsWith("vec4"))
                {
                    fieldAccess = value.FieldSpan.Index switch
                    {
                        0 => ".x",
                        1 => ".y",
                        2 => ".z",
                        3 => ".w",
                        _ => fieldAccess
                    };
                }

                AppendLine($"{finalPrefix}{standardTarget} = {standardSource}{fieldAccess};");
            }
        }

        public override void GenerateCode(global::ILGPU.IR.Values.SetField value)
        {
            var target = Load(value.ObjectValue);
            var val = Load(value.Value);
            // Directly update the field of the hoisted variable
            // Note: This relies on 'target' being a mutable 'var' (hoisted primitive)
            // Vector-typed target (Index2D/3D or an AsAligned16-forced vec4<f32> struct)
            // sets lanes by swizzle, not struct members.
            string setFieldAccess = $".field_{value.FieldSpan.Index}";
            var setTypeStr = TypeGenerator[value.ObjectValue.Type];
            if (setTypeStr.StartsWith("vec2") || setTypeStr.StartsWith("vec3") || setTypeStr.StartsWith("vec4"))
            {
                setFieldAccess = value.FieldSpan.Index switch
                {
                    0 => ".x",
                    1 => ".y",
                    2 => ".z",
                    3 => ".w",
                    _ => setFieldAccess
                };
            }
            AppendLine($"{target}{setFieldAccess} = {val};");

            // Define the result value to maintain connectivity for downstream users (like Phi)
            // Since we mutated 'target' in place, the result 'value' is logically equivalent to 'target'
            // Use Declare() which checks declaredVariables to avoid duplicate declarations
            // when the variable was already hoisted by the phi pre-scan pass.
            var res = Allocate(value);
            Declare(res);
            AppendLine($"{res.Name} = {target};");
        }

        private static string GetArithmeticOp(BinaryArithmeticKind kind)
        {
            switch (kind)
            {
                case BinaryArithmeticKind.Add: return "+";
                case BinaryArithmeticKind.Sub: return "-";
                case BinaryArithmeticKind.Mul: return "*";
                case BinaryArithmeticKind.Div: return "/";
                case BinaryArithmeticKind.Rem: return "%";
                case BinaryArithmeticKind.And: return "&";
                case BinaryArithmeticKind.Or: return "|";
                case BinaryArithmeticKind.Xor: return "^";
                case BinaryArithmeticKind.Shl: return "<<";
                case BinaryArithmeticKind.Shr: return ">>";
                default: throw new NotSupportedException($"Binary op {kind} not supported.");
            }
        }
        private static string GetCompareOp(CompareKind kind)
        {
            switch (kind)
            {
                case CompareKind.Equal: return "==";
                case CompareKind.NotEqual: return "!=";
                case CompareKind.LessThan: return "<";
                case CompareKind.LessEqual: return "<=";
                case CompareKind.GreaterThan: return ">";
                case CompareKind.GreaterEqual: return ">=";
                default: throw new NotSupportedException($"Compare op {kind} not supported.");
            }
        }
        public override void GenerateCode(LoadFieldAddress value)
        {
            if (ResolveToParameter(value.Source) is global::ILGPU.IR.Values.Parameter param)
            {
                int paramOffset = KernelParamOffset;
                if (param.Index < paramOffset)
                {
                    var target = Load(value);
                    var source = Load(value.Source);
                    if (EntryPoint.IndexType == IndexType.Index2D)
                    {
                        string comp = value.FieldSpan.Index == 0 ? "x" : "y";
                        AppendLine($"var temp_{target.Name} : i32 = {source}.{comp};");
                        AppendLine($"let {target} = &temp_{target.Name};");
                        return;
                    }
                }
            }
            // Handle field address of a packed struct element pointer.
            // Without this, the default codegen emits (*v_X).field_N on an array<u32> binding → WGSL type error.
            {
                var sourceVar = Load(value.Source);
                if (_packedStructLEAVars.TryGetValue(sourceVar.ToString(), out var psLFA))
                {
                    int fieldIdx = value.FieldSpan.Index;
                    var field = psLFA.Layout[fieldIdx];
                    var target = Load(value);
                    string sourceBaseIdx = $"{sourceVar}_base_idx";
                    AppendLine($"let {target.Name}_base_idx = {sourceBaseIdx} + {(field.ByteAddressed ? field.ByteOffset : field.U32Offset)};");
                    AppendLine($"let {target.Name} = &{psLFA.BindingName};");
                    if (field.IsEmuF64)
                        _emulatedVarMappings[target.Name] = (-1, -1, true);
                    else if (field.IsEmuI64OrU64)
                        _emulatedVarMappings[target.Name] = (-1, -1, false);
                    else
                        _packedScalarFieldPtrs[target.Name] = (psLFA.BindingName, field);
                    return;
                }
            }
            base.GenerateCode(value);
        }





        protected override void Declare(Variable variable)
        {
            if (_useDeferredDeclarations)
            {
                if (declaredVariables.Contains(variable.Name)) return;
                declaredVariables.Add(variable.Name);
                if (variable.Type.StartsWith("ptr<")) return;
                _deferredVarDeclarations.Add($"    var {variable.Name} : {variable.Type};");
                return;
            }
            base.Declare(variable);
        }

        public override void GenerateCode(PhiValue phiValue)
        {
            // Phi values are handled at the branch level in this state-machine model.
            // We don't emit code here, but the values will be pulled by the branching logic.
        }

        /// <param name="value">The value to resolve.</param>
        /// <param name="throughSubViews">Also resolve through <c>SubViewValue</c> nodes (which parameter a pointer belongs
        /// to). Off by default: callers such as GetViewLength must not treat a sub-view as the whole parameter.</param>
        private global::ILGPU.IR.Values.Parameter? ResolveToParameter(global::ILGPU.IR.Value value, bool throughSubViews = false)
        {
            if (value is global::ILGPU.IR.Values.Parameter p)
            {
                // A view parameter of a helper being emitted per binding tuple (TryEmitMonomorphizedHelperCall) stands
                // for its root view of the kernel, as an arm of a chosen view does: its accesses are the root's accesses.
                if (p.Method != Method && _chosenViewRoots.TryGetValue(p, out var helperRoot))
                    return ResolveToParameter(helperRoot.Resolve(), throughSubViews);
                // a local-array view parameter of a helper being emitted is no buffer of the kernel
                if (p.Method != Method && _localViewParams.ContainsKey(p))
                    return null;
                return p;
            }
            if (value is GetField gf) return ResolveToParameter(gf.ObjectValue, throughSubViews);

            if (value is global::ILGPU.IR.Values.Load load) return ResolveToParameter(load.Source, throughSubViews);
            if (value is LoadElementAddress lea) return ResolveToParameter(lea.Source, throughSubViews);
            if (value is LoadFieldAddress lfa) return ResolveToParameter(lfa.Source, throughSubViews);
            if (value is global::ILGPU.IR.Values.NewView nv) return ResolveToParameter(nv.Pointer, throughSubViews);
            // an alignment hint is the same view (same start and length) or pointer
            if (value is AsAligned aligned) return ResolveToParameter(aligned.Source.Resolve(), throughSubViews);
            if (throughSubViews && value is global::ILGPU.IR.Values.SubViewValue sv) return ResolveToParameter(sv.Source, throughSubViews);

            if (_indexParameterAddress != null && value == _indexParameterAddress)
            {
                return Method.Parameters[0];
            }

            return null;
        }

        /// <summary>
        /// Kernel-specific GetViewLength: resolves the view back to a kernel parameter
        /// and emits i32(arrayLength(&amp;paramN)) for storage buffer bindings.
        /// </summary>
        public override void GenerateCode(global::ILGPU.IR.Values.GetViewLength value)
        {
            var target = Load(value);

            // A view of a vec4-packed shared array (a view cast's length is its source's scaled by the element sizes).
            if (TryResolveVec4SharedView(value.View, out _, out _, out _) && Vec4SharedViewLengthExpr(value.View) is string vec4SharedLength)
            {
                string vec4Prefix = _hoistedPrimitives.Contains(value) ? "" : "let ";
                AppendLine($"{vec4Prefix}{target} = {ConvertLengthExpr(vec4SharedLength, "i32", TypeGenerator[value.Type])};");
                return;
            }

            // A view chosen at run time (or a view parameter of a helper emitted per binding tuple) carries its length
            // in a variable of its own.
            var lengthView = StripViewCasts(value.View);
            if (_chosenViewRoots.ContainsKey(lengthView) || (lengthView is global::ILGPU.IR.Values.Parameter lengthParam && _localViewParams.ContainsKey(lengthParam)))
            {
                string chosenPrefix = _hoistedPrimitives.Contains(value) ? "" : "let ";
                AppendLine($"{chosenPrefix}{target} = {ChosenViewVar(lengthView, "vl")};");
                return;
            }

            // A view of a LOCAL array (LocalMemory.Allocate) carries its length. It traces to no parameter, and the base
            // path below emitted `arrayLength(&v_arr)`, which WGSL defines only for runtime-sized storage arrays: an
            // invalid shader ("Invalid BindGroupLayout ... due to a previous error"; LvbTmp_IntOnly, 2026-11-09).
            if (LocalArrayOf(value.View) is not null && StripViewCasts(value.View) is NewView localView)
            {
                string prefix = _hoistedPrimitives.Contains(value) ? "" : "let ";
                string length = Load(localView.Length).ToString();
                bool lengthIs64 = Backend.EnableI64Emulation && localView.Length.Resolve().BasicValueType == BasicValueType.Int64;
                AppendLine($"{prefix}{target} = {ConvertLengthExpr(length, lengthIs64 ? "emu_i64" : "i32", TypeGenerator[value.Type])};");
                return;
            }

            // Try to resolve the view to a kernel parameter
            if (ResolveToParameter(value.View) is global::ILGPU.IR.Values.Parameter param
                && param.Index >= KernelParamOffset)
            {
                string prefix = _hoistedPrimitives.Contains(value) ? "" : "let ";
                AppendLine($"{prefix}{target} = {ParamViewLengthExpr(param, TypeGenerator[value.Type])};");
                return;
            }

            // Fallback to base implementation
            base.GenerateCode(value);
        }

        /// <summary>
        /// The element count of kernel view parameter <paramref name="param"/> as a WGSL expression of type
        /// <paramref name="targetWgslType"/> (an <c>i32</c>, or <c>emu_i64</c> under 64-bit emulation).
        /// </summary>
        private string ParamViewLengthExpr(global::ILGPU.IR.Values.Parameter param, string targetWgslType)
        {
            {
                string lengthExpr;

                // Direct-param coalesce member: arrayLength() is the SHARED binding's u32 count (the sum of
                // all members) - a member whose length is read has a count slot of its own (below,
                // ReserveCoalesceMemberCountSlots), so this arrayLength form is only the non-member default.
                lengthExpr = $"i32(arrayLength(&{(_directParamCoalesceMembership.TryGetValue(param.Index, out var dpLenGroup) ? dpLenGroup.BindingName : $"param{param.Index}")}))";

                // For packed struct params, arrayLength() returns u32 count — divide by stride to get logical element count
                if (_packedStructLayouts.TryGetValue(param.Index, out var psLenLayout))
                {
                    int psStridelen = psLenLayout[0].StrideU32s;
                    lengthExpr = psLenLayout[0].ByteAddressed
                        ? $"({lengthExpr} * 4 / {psLenLayout[0].ElemBytes})"
                        : $"({lengthExpr} / {psStridelen})";
                }

                // For sub-word params, arrayLength() returns atomic<u32> count; logical element
                // count = physical * elements-per-word. Packed QInt4 (8/word) is derived straight
                // from the ELEMENT TYPE here, NOT _subWordParams: the sub-word registration is
                // path/order-dependent (pre-body block, LEA, body-struct synthetic index) and has
                // gaps for length-before-index reads, so some radix kernels read view.Length before
                // QInt4 is registered -> bare arrayLength() (HALF the count) -> the sort processed
                // half its keys (the WebGPU QInt4 radix mis-sort). The element type is always known.
                if (GetBufferElementType(param.ParameterType) is PrimitiveType qiLenPt
                    && (qiLenPt.BasicValueType == BasicValueType.QInt4
                        || qiLenPt.BasicValueType == BasicValueType.Float4E2M1))
                {
                    // Packed 4-bit (QInt4/QUInt4 AND FP4). arrayLength*8 ROUNDS UP to the 32-bit-word
                    // boundary - wrong for N not a multiple of 8. Prefer the host's TRUE element count
                    // sent in the count slot (reserved for direct packed-4-bit params); fall back to the
                    // round-up only if no slot was allocated.
                    if (_viewCountScalarSlots.TryGetValue(param.Index, out int dpCntSlot))
                        lengthExpr = $"i32(_scalar_params[{dpCntSlot}])";
                    else
                        lengthExpr = $"({lengthExpr} * 8)";
                }
                else if (_viewCountScalarSlots.TryGetValue(param.Index, out int swCntSlot)
                    || _coalesceCountSlots.TryGetValue(param.Index, out swCntSlot))
                {
                    // Sub-word view with a true-element-count slot (reserved when its length is read): exact,
                    // where arrayLength * elementsPerWord rounds up to the word boundary.
                    lengthExpr = $"i32(_scalar_params[{swCntSlot}])";
                }
                else if (_subWordParams.TryGetValue(param.Index, out var swElemSize))
                {
                    int elemsPerWord = 4 / swElemSize; // 4 for Int8/FP8, 2 for Int16/Float16/bf16
                    lengthExpr = $"({lengthExpr} * {elemsPerWord})";
                }

                // Handle emulated i64 case
                if (Backend.EnableI64Emulation &&
                    (targetWgslType == "emu_i64" || targetWgslType == "emu_u64"))
                {
                    lengthExpr = $"i64_from_i32({lengthExpr})";
                }

                return lengthExpr;
            }
        }

        protected override bool IsAtomicPointer(Value ptr)
        {
            // A view FIELD of a struct parameter (ArrayView1D<T, Stride1D.Dense> is one: its view is field 0) is atomic per
            // field: the scan records it in _bodyStructAtomicFields, NOT _atomicParameters, and the binding is declared
            // array<atomic<T>> (atomic<u32> for uint / float / emulated 64-bit) from that set. Checking only
            // _atomicParameters here emitted a plain store into it as `*p = v` (and plain loads as `*p`) - an i32
            // assigned to an atomic<i32>, which Tint rejects (naga accepts), so the pipeline was invalid and the launch
            // silently did nothing (SpawnDev.ILGPU.ML face decode, Tuvok 2026-11-01;
            // AtomicIntBuffer_AppendSlotAndPlainStore_MatchesOracle). Checked first: the plain resolve below walks the
            // same GetField to the parameter and would answer for the whole struct.
            if (_bodyStructAtomicFields.Count > 0
                && ResolveToParameterWithFieldChain(ptr, out var fieldParam, out var fieldIdx) && fieldIdx >= 0)
            {
                if (_bodyStructAtomicFields.Contains((fieldParam!.Index, fieldIdx))) return true;
            }
            // A pointer into a sub-view belongs to the parameter the sub-view was cut from.
            if (ResolveToParameter(ptr, throughSubViews: true) is global::ILGPU.IR.Values.Parameter param)
            {
                return _atomicParameters.Contains(param.Index);
            }
            // An element of a shared array an atomic touches: the array is array<atomic<T>, N>, so its plain loads and
            // stores are atomicLoad / atomicStore too.
            if (_atomicSharedAllocas.Count > 0 && ResolveToSharedAlloca(ptr) is Alloca shared
                && _atomicSharedAllocas.Contains(shared))
                return true;
            return base.IsAtomicPointer(ptr);
        }

        /// <summary>Shared (workgroup) allocas that an Atomic.* op of the kernel targets (see <see cref="ScanForSharedAtomics"/>).</summary>
        private readonly HashSet<Value> _atomicSharedAllocas = new();

        /// <summary>The shared alloca a pointer or view points into, through element addresses, sub-views, views and casts.</summary>
        private static Alloca? ResolveToSharedAlloca(Value value)
        {
            for (int depth = 0; depth < 32; depth++)
            {
                value = value.Resolve();
                switch (value)
                {
                    case Alloca alloca:
                        return alloca.AddressSpace == MemoryAddressSpace.Shared ? alloca : null;
                    case LoadElementAddress lea:
                        value = lea.Source;
                        break;
                    case SubViewValue sv:
                        value = sv.Source;
                        break;
                    case AsAligned aligned:
                        value = aligned.Source;
                        break;
                    case NewView nv:
                        value = nv.Pointer;
                        break;
                    case BaseAddressSpaceCast cast:
                        value = cast.Value;
                        break;
                    default:
                        return null;
                }
            }
            return null;
        }

        private void ScanForSharedAtomics()
        {
            foreach (var block in Method.Blocks)
                foreach (var entry in block)
                    if (entry.Value is AtomicValue atomic && ResolveToSharedAlloca(atomic.Target) is Alloca shared)
                        _atomicSharedAllocas.Add(shared);
        }

        #endregion


        /// <summary>
        /// True when a loop of the kernel has more than one header: an irreducible region (two entries into one
        /// cycle), which the structured generator cannot express.
        /// </summary>
        private bool HasIrreducibleLoop()
        {
            foreach (var loop in _loops)
                if (loop.Headers.Length > 1)
                    return true;
            return false;
        }

        /// <summary>
        /// Emits the kernel body as a state machine, for an irreducible control flow graph: the entry block at
        /// function scope (its pointer aliases stay visible to every block), then
        /// <c>loop { switch (current_block) { case k: { block k; phi copies; current_block = next; } } }</c>.
        /// A return is a plain <c>return;</c>. Kernels with barriers are rejected: a barrier in a state machine is
        /// not in uniform control flow.
        /// </summary>
        private void GenerateIrreducibleStateMachine()
        {
            if (_usesBarriers)
                throw new NotSupportedException(
                    $"WebGPU: kernel '{Method.Name}' has irreducible control flow (a goto into a loop) and uses barriers; " +
                    "WGSL cannot express that in uniform control flow. Restructure the loop so it has a single entry.");
            if (WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[WGSL-SM] '{Method.Name}': irreducible control flow, {Method.Blocks.Count} blocks as a state machine");

            var entry = Method.EntryBlock;
            bool entryOutside = entry.Predecessors.Length == 0;
            AppendLine("var current_block : i32 = 0;");
            if (entryOutside)
            {
                GenerateBasicBlockCode(entry);
                EmitStateMachineTerminator(entry);
            }
            AppendLine("loop {");
            PushIndent();
            AppendLine("switch (current_block) {");
            PushIndent();
            foreach (var block in Method.Blocks)
            {
                if (entryOutside && block == entry)
                    continue;
                AppendLine($"case {GetBlockIndex(block)}: {{");
                PushIndent();
                GenerateBasicBlockCode(block);
                EmitStateMachineTerminator(block);
                PopIndent();
                AppendLine("}");
            }
            AppendLine("default: { return; }");
            PopIndent();
            AppendLine("}");
            PopIndent();
            AppendLine("}");
        }

        /// <summary>
        /// A block's terminator in <see cref="GenerateIrreducibleStateMachine"/>: the phi copies of the edge taken,
        /// then <c>current_block</c> = its target; a return returns.
        /// </summary>
        private void EmitStateMachineTerminator(BasicBlock block)
        {
            switch (block.Terminator)
            {
                case ReturnTerminator:
                    AppendLine("return;");
                    break;
                case UnconditionalBranch jump:
                    PushPhiValues(jump.Target, block);
                    AppendLine($"current_block = {GetBlockIndex(jump.Target)};");
                    break;
                case IfBranch branch:
                {
                    var condition = Load(branch.Condition);
                    AppendLine($"if ({condition}) {{");
                    PushIndent();
                    PushPhiValues(branch.TrueTarget, block);
                    AppendLine($"current_block = {GetBlockIndex(branch.TrueTarget)};");
                    PopIndent();
                    AppendLine("} else {");
                    PushIndent();
                    PushPhiValues(branch.FalseTarget, block);
                    AppendLine($"current_block = {GetBlockIndex(branch.FalseTarget)};");
                    PopIndent();
                    AppendLine("}");
                    break;
                }
                case SwitchBranch select:
                {
                    var selector = Load(select.Condition);
                    AppendLine($"switch ({selector}) {{");
                    PushIndent();
                    for (int i = 0; i < select.NumCasesWithoutDefault; i++)
                    {
                        var target = select.GetCaseTarget(i);
                        AppendLine($"case {i}: {{");
                        PushIndent();
                        PushPhiValues(target, block);
                        AppendLine($"current_block = {GetBlockIndex(target)};");
                        PopIndent();
                        AppendLine("}");
                    }
                    AppendLine("default: {");
                    PushIndent();
                    PushPhiValues(select.DefaultBlock, block);
                    AppendLine($"current_block = {GetBlockIndex(select.DefaultBlock)};");
                    PopIndent();
                    AppendLine("}");
                    PopIndent();
                    AppendLine("}");
                    break;
                }
                default:
                    throw new NotSupportedException(
                        $"WebGPU: terminator {block.Terminator} in the state machine of '{Method.Name}'");
            }
        }

        private void GenerateBasicBlockCode(BasicBlock block)
        {
            foreach (var value in block)
            {
                // Skip Terminators (handled by Structured Logic)
                if (value.Value is global::ILGPU.IR.Values.TerminatorValue) continue;
                GenerateCodeFor(value.Value);
            }
        }

        private void GenerateStructuredCode(BasicBlock block, BasicBlock? stopBlock, global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd)
        {
            var visited = new HashSet<BasicBlock>(new BasicBlock.Comparer());

            // Only the sites THIS body adds are resolved at its end: a helper function (ViewHelpers) is emitted through here
            // in the middle of the kernel, into a buffer of its own, while the kernel's own guard clauses are still pending.
            // Resolving the whole list there did not find the kernel's lines in the helper's buffer, then cleared them, and
            // their placeholders stayed in the WGSL ("if (/*__UFIF0__*/) {", 5.4.47; Lore, Codecs on an RX 590, 2026-11-24).
            int firstGuardSite = _ufGuardSites.Count;

            GenerateStructuredCodeRecursive(block, stopBlock, pd, visited);

            // Returning guard clauses (BeginUniformIf): the threads that return do not reach the barriers AFTER the guard,
            // so those decide; resolved now that the whole body is emitted, innermost (latest) first so an outer guard
            // sees an inner broadcast. Located afresh: an enclosing loop's flag substitution can shift the text before it.
            for (int i = _ufGuardSites.Count - 1; i >= firstGuardSite; i--)
            {
                var site = _ufGuardSites[i];
                int pos = Builder.ToString().IndexOf(site.PreLine, StringComparison.Ordinal);
                if (pos >= 0) EndUniformIf(site with { StartPos = pos });
            }
            _ufGuardSites.RemoveRange(firstGuardSite, _ufGuardSites.Count - firstGuardSite);
        }

        private void GenerateStructuredCodeRecursive(BasicBlock? block, BasicBlock? stopBlock, global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd, HashSet<BasicBlock> visited, Loops<ReversePostOrder, Forwards>.Node? currentLoop = null)
        {
            while (block != null && block != stopBlock)
            {
                // Check if this block is a loop header that we're entering for the first time
                Loops<ReversePostOrder, Forwards>.Node? loopNode = null;
                foreach (var loop in _loops)
                {
                    foreach (var header in loop.Headers)
                    {
                        if (header == block)
                        {
                            loopNode = loop;
                            break;
                        }
                    }
                    if (loopNode != null) break;
                }

                if (loopNode != null && !visited.Contains(block))
                {
                    // Entering a loop — emit a WGSL loop {} construct
                    visited.Add(block);
                    var headerExitBlock = GenerateLoopConstruct(block, loopNode, stopBlock, pd, visited);
                    var loopExitInfo = _loopExitInfo[loopNode];
                    if (loopExitInfo.Divergent.Count > 0)
                    {
                        var normalStart = headerExitBlock ?? (loopNode.Exits.Length > 0 ? loopNode.Exits[0] : null);
                        block = EmitDivergentLoopExits(loopExitInfo, normalStart, stopBlock, pd, visited, currentLoop);
                        continue;
                    }

                    // After the loop, continue with the header's exit target.
                    // IMPORTANT: Use the header's exit target (returned by GenerateLoopConstruct),
                    // NOT loopNode.Exits[0]. The Exits array may contain body-break-specific
                    // intermediate blocks (e.g., blocks with `flagged = true` assignments) that
                    // should NOT be emitted after the loop — their code belongs exclusively to
                    // the body break path and was already handled inside the loop construct.
                    // Using the header's exit target ensures we start from the correct post-loop
                    // continuation point (typically the merge block shared by all exit paths).
                    if (headerExitBlock != null || loopNode.Exits.Length > 0)
                    {
                        // Prefer the header's exit target; fall back to Exits[0] for
                        // unconditional-branch headers or other edge cases.
                        block = headerExitBlock ?? loopNode.Exits[0];
                        if (WebGPU.Backend.WebGPUBackend.VerboseLogging && _isScanKernel)
                            WebGPUBackend.Log($"[CODEGEN] Post-loop exit: start=B{block.Id} stopBlock=B{stopBlock?.Id}");
                        // Skip pass-through blocks in the exit chain, but never
                        // skip past the stopBlock — the caller owns that boundary.
                        int skipLimit = 10;
                        while (block != null && block != stopBlock && skipLimit-- > 0)
                        {
                            if (block.Terminator is global::ILGPU.IR.Values.UnconditionalBranch exitUBranch
                                && !HasNonPhiInstructions(block))
                            {
                                // Pure pass-through block — mark visited and skip
                                if (WebGPU.Backend.WebGPUBackend.VerboseLogging && _isScanKernel)
                                    WebGPUBackend.Log($"[CODEGEN]   Skip pass-through B{block.Id} → B{exitUBranch.Target.Id}");
                                visited.Add(block);
                                // Skipping the block skips its branch, so its edge's phi moves are ours to emit. The
                                // break already pushed them for every target EXCEPT an enclosing loop's header
                                // (EmitIntermediateBlocksToExit stops there): that edge is the enclosing loop's back
                                // edge, and without its moves the loop-carried values never advance (2026-10-25,
                                // Codecs Vp8lEncodeGpu.WriteCodeDefinition: an if/else arm ending in an inner loop that
                                // exits through a pass-through block spun forever on WebGPU).
                                if (IsHeaderOfEnclosingLoop(exitUBranch.Target, loopNode))
                                    PushPhiValues(exitUBranch.Target, block);
                                block = exitUBranch.Target;
                            }
                            else
                            {
                                break; // Found a block with real code or conditional branch
                            }
                        }
                    }
                    else
                    {
                        block = null;
                    }
                    continue;
                }

                // Back-edge check: if this is a loop header we've already visited,
                // this is a back-edge — the loop handles re-iteration implicitly.
                // A bare return path is the exception: with return-aware merges (StructuredReturnMerge) several arms
                // can each end in the shared, code-free exit, and every one of them must emit its `return;`. Skipping
                // it as "visited" would fall through into the code after the if.
                if (visited.Contains(block)
                    && !(currentLoop == null && SpawnDev.ILGPU.CodeGen.StructuredReturnMerge.IsCodeFreeReturnPath(block)))
                {
                    // If we're inside a loop and this is the header, the phi values for the back-edge were pushed by
                    // whoever sent us here; the loop iterates naturally from the top level of its body. Inside an
                    // if-arm it must `continue` (see the UnconditionalBranch back-edge below).
                    if (currentLoop != null && IsLoopHeader(block, currentLoop)
                        && (stopBlock == null || !IsLoopHeader(stopBlock, currentLoop)))
                        AppendLine("continue;");
                    break;
                }
                visited.Add(block);

                // If we're inside a loop and this block is OUTSIDE the loop,
                // we shouldn't be here. This shouldn't happen if stopBlock is set correctly.
                if (currentLoop != null && !currentLoop.Contains(block))
                {
                    // Reached a block outside the loop along a path the branch-exit checks did not see
                    // (e.g. through a conditional): leave the loop for it instead of silently stopping.
                    EmitExitOfEnclosingLoop(block, currentLoop, visited);
                    break;
                }

                // Emit Block Body — with diagnostic annotations for scan kernels
                if (WebGPU.Backend.WebGPUBackend.VerboseLogging && _isScanKernel)
                {
                    var termDesc = block.Terminator switch
                    {
                        global::ILGPU.IR.Values.IfBranch ib => $"IfBranch(T=B{ib.TrueTarget.Id},F=B{ib.FalseTarget.Id})",
                        global::ILGPU.IR.Values.UnconditionalBranch ub => $"UBranch(B{ub.Target.Id})",
                        global::ILGPU.IR.Values.ReturnTerminator _ => "Return",
                        _ => block.Terminator?.GetType().Name ?? "?"
                    };
                    string loopInfo = currentLoop != null ? $" inLoop" : "";
                    string stopInfo = stopBlock != null ? $" stop=B{stopBlock.Id}" : "";
                    AppendLine($"// BB_{block.Id} ({termDesc}{loopInfo}{stopInfo})");
                    WebGPUBackend.Log($"[CODEGEN] Process BB_{block.Id} {termDesc}{loopInfo}{stopInfo}");
                }
                GenerateBasicBlockCode(block);

                var terminator = block.Terminator;

                if (terminator is global::ILGPU.IR.Values.IfBranch branch)
                {
                    var trueTarget = branch.TrueTarget;
                    var falseTarget = branch.FalseTarget;

                    // Check if we're inside a loop and one target exits the loop
                    if (currentLoop != null)
                    {
                        // DEBUG IL FIX: Use transitive exit detection.
                        // In Debug builds, Roslyn inserts intermediate blocks between
                        // branches and the actual loop exit. We follow unconditional
                        // branch chains to detect indirect exits.
                        bool trueExitsLoop = ExitsLoopTransitively(trueTarget, currentLoop, out var trueExitBlock);
                        bool falseExitsLoop = ExitsLoopTransitively(falseTarget, currentLoop, out var falseExitBlock);
                        bool trueIsBackEdge = IsLoopHeader(trueTarget, currentLoop);
                        bool falseIsBackEdge = IsLoopHeader(falseTarget, currentLoop);

                        // Case: if (cond) break/return; — true exits loop (directly or transitively)
                        if (trueExitsLoop && !falseExitsLoop)
                        {
                            AppendLine($"if ({BeginLoopExitIf(branch.Condition, false, currentLoop)}) {{");
                            PushIndent();
                            // return / plain break / flagged break (divergent destination).
                            EmitBodyBreak(trueTarget, trueExitBlock, block, currentLoop, visited);
                            PopIndent();
                            AppendLine("}");
                            PushPhiValues(falseTarget, block);
                            block = falseTarget;
                            continue;
                        }
                        // Case: if (!cond) break/return; — false exits loop (directly or transitively)
                        else if (falseExitsLoop && !trueExitsLoop)
                        {
                            AppendLine($"if ({BeginLoopExitIf(branch.Condition, true, currentLoop)}) {{");
                            PushIndent();
                            EmitBodyBreak(falseTarget, falseExitBlock, block, currentLoop, visited);
                            PopIndent();
                            AppendLine("}");
                            PushPhiValues(trueTarget, block);
                            block = trueTarget;
                            continue;
                        }
                        // Case: if (cond) continue; — true goes back to header
                        else if (trueIsBackEdge && !falseIsBackEdge)
                        {
                            AppendLine($"if ({BeginLoopExitIf(branch.Condition, false, currentLoop)}) {{");
                            PushIndent();
                            PushPhiValues(trueTarget, block);
                            AppendLine("continue;");
                            PopIndent();
                            AppendLine("}");
                            PushPhiValues(falseTarget, block);
                            block = falseTarget;
                            continue;
                        }
                        // Case: if (!cond) continue; — false goes back to header
                        else if (falseIsBackEdge && !trueIsBackEdge)
                        {
                            AppendLine($"if ({BeginLoopExitIf(branch.Condition, true, currentLoop)}) {{");
                            PushIndent();
                            PushPhiValues(falseTarget, block);
                            AppendLine("continue;");
                            PopIndent();
                            AppendLine("}");
                            PushPhiValues(trueTarget, block);
                            block = trueTarget;
                            continue;
                        }
                    }

                    // Standard if/else handling (no loop break/continue)
                    BasicBlock? mergeNode = ComputeIfMergeNode(block, trueTarget, falseTarget, stopBlock, pd, currentLoop);

                    // An early `return` in an arm makes the function's exit the post-dominator; merging there emits the
                    // rest of the function inside every arm (3^N for N `if (a || b) { ..; if (full) return; .. }` blocks:
                    // AubsCraft's LOD mesh kernel never finished compiling). Merge where the non-returning paths meet;
                    // the returning ones emit `return;` in place. Inside a loop, EmitBodyBreak owns early exits.
                    if (currentLoop == null && (mergeNode == null || mergeNode.Terminator is global::ILGPU.IR.Values.ReturnTerminator))
                    {
                        _returnMerge ??= new SpawnDev.ILGPU.CodeGen.StructuredReturnMerge();
                        var returnAwareMerge = _returnMerge.FindMerge(trueTarget, falseTarget, stopBlock);
                        if (returnAwareMerge != null)
                        {
                            mergeNode = returnAwareMerge;
                            // One arm only returns: write it as a guard clause and continue with the other arm at THIS
                            // scope. That arm dominates the code after the merge, so what it declares (a local array,
                            // a let binding) must stay visible there; emitting it inside `if {..} else { return; }`
                            // scoped `var local_arr_0` to the if (LocalArray_DynamicIndex_MatchesCpuOracle, 2026-10-02).
                            bool trueReaches = _returnMerge.Reaches(trueTarget, mergeNode);
                            bool falseReaches = _returnMerge.Reaches(falseTarget, mergeNode);
                            if (trueReaches != falseReaches)
                            {
                                var returning = trueReaches ? falseTarget : trueTarget;
                                var continuing = trueReaches ? trueTarget : falseTarget;
                                var ufCond = BeginUniformIf(branch.Condition, trueReaches, currentLoop, out var ufSite);
                                AppendLine($"if ({ufCond}) {{");
                                PushIndent();
                                PushPhiValues(returning, block);
                                visited.ExceptWith(_returnMerge.ReturningRegion(returning));
                                GenerateStructuredCodeRecursive(returning, mergeNode, pd, visited, currentLoop);
                                PopIndent();
                                AppendLine("}");
                                // a returning guard: the barriers that matter come AFTER it (the threads that returned do
                                // not reach them), so the rest of the function decides; resolved when the function ends
                                if (ufSite != null) _ufGuardSites.Add(ufSite);
                                PushPhiValues(continuing, block);
                                block = continuing;
                                continue;
                            }
                        }
                    }

                    EmitIfElseArms(block, branch, mergeNode, pd, visited, currentLoop);

                    if (WebGPU.Backend.WebGPUBackend.VerboseLogging && _isScanKernel && mergeNode != null)
                        AppendLine($"// MERGE → BB_{mergeNode.Id}");
                    block = mergeNode;
                }
                else if (terminator is global::ILGPU.IR.Values.UnconditionalBranch uBranch)
                {
                    PushPhiValues(uBranch.Target, block);

                    // Check if this is a back-edge to the loop header (implicit continue)
                    if (currentLoop != null && IsLoopHeader(uBranch.Target, currentLoop))
                    {
                        // Back-edge: phi values pushed. At the top level of the loop body (stopBlock = the header) the
                        // loop continues naturally. Inside an if-arm, code can follow the arm: ComputeIfMergeNode's
                        // fallback picks a target that reaches the header as the merge even when the other arm goes
                        // back to the header on its own, so that arm must `continue` or it falls into the merge's code.
                        // (2026-10-29, Codecs CELT quant_partition as an explicit-stack loop: the "pop and resume
                        // parent" arm fell into the "push second child" arm, and the walk never ended on WebGPU.)
                        if (stopBlock == null || !IsLoopHeader(stopBlock, currentLoop))
                            AppendLine("continue;");
                        block = null;
                    }
                    else
                    {
                        block = uBranch.Target;
                    }
                }
                else if (terminator is global::ILGPU.IR.Values.ReturnTerminator returnTerminator)
                {
                    // the kernel returns nothing; a view helper emitted as a function returns its value
                    AppendLine(_emittingHelperFunction && !returnTerminator.IsVoidReturn
                        ? $"return {Load(returnTerminator.ReturnValue.Resolve())};"
                        : "return;");
                    block = null;
                }
                else if (terminator is global::ILGPU.IR.Values.SwitchBranch sw)
                {
                    block = EmitStructuredSwitch(sw, block, stopBlock, pd, visited, currentLoop);
                }
                else
                {
                    throw new NotSupportedException($"WGSL structured codegen: unhandled terminator {terminator?.GetType().Name ?? "null"} in {Method.Name}.");
                }
            }
        }

        /// <summary>
        /// The block where the two arms of the if-branch at <paramref name="block"/> rejoin: the post-dominator,
        /// clamped to the enclosing loop. The post-dominator tree is computed over the full CFG and can cross
        /// loop boundaries; unclamped, the recursive if/else calls would process blocks beyond the loop, then set
        /// block=mergeNode (outside), making the walker's currentLoop.Contains check break and skip the rest of the
        /// loop body. (Extracted unchanged from <see cref="GenerateStructuredCodeRecursive"/> so the loop header,
        /// whose branch has both targets inside the loop, can use it too.)
        /// </summary>
        private BasicBlock? ComputeIfMergeNode(
            BasicBlock block,
            BasicBlock trueTarget,
            BasicBlock falseTarget,
            BasicBlock? stopBlock,
            global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd,
            Loops<ReversePostOrder, Forwards>.Node? currentLoop)
        {
            BasicBlock? mergeNode = pd.GetImmediateDominator(block);
            if (mergeNode == block) mergeNode = null;

            if (currentLoop != null && mergeNode != null && !currentLoop.Contains(mergeNode))
            {
                if (WebGPU.Backend.WebGPUBackend.VerboseLogging && _isScanKernel)
                    WebGPUBackend.Log($"[CODEGEN] CLAMP mergeNode B{mergeNode.Id} (outside loop) → searching for in-loop merge");

                // FIX: When the post-dominator is outside the loop (due to a break-exit
                // path), find the actual in-loop convergence point. If one branch target
                // is a back-edge block (reaches the loop header through a UB chain),
                // it's the in-loop merge — both branches converge there before back-edging.
                // Without this, the continuation code (sum += val; i++) gets placed inside
                // one branch and the other branch's non-exit paths can't reach it.
                // The first block BOTH arms reach in the loop (StructuredLoopMerge). The old guess - a target that
                // reaches the header through unconditional branches - can be one arm's own block; the other arm
                // then walked through the latch and this arm never reached it (infinite loop, 2026-09-28).
                BasicBlock? inLoopMerge = SpawnDev.ILGPU.CodeGen.StructuredLoopMerge.FindInLoopMerge(trueTarget, falseTarget, currentLoop);
                if (inLoopMerge == null)
                {
                    if (currentLoop.Contains(trueTarget) && ReachesHeaderThroughUBChain(trueTarget, currentLoop))
                        inLoopMerge = trueTarget;
                    else if (currentLoop.Contains(falseTarget) && ReachesHeaderThroughUBChain(falseTarget, currentLoop))
                        inLoopMerge = falseTarget;
                }

                mergeNode = inLoopMerge ?? stopBlock;
            }

            return mergeNode;
        }

        /// <summary>
        /// Emits <c>if (cond) { true arm } else { false arm }</c> for the if-branch at <paramref name="block"/>, each
        /// arm running up to <paramref name="mergeNode"/>; the caller continues the walk at the merge. (Extracted
        /// unchanged from <see cref="GenerateStructuredCodeRecursive"/>.)
        /// </summary>
        private void EmitIfElseArms(
            BasicBlock block,
            global::ILGPU.IR.Values.IfBranch branch,
            BasicBlock? mergeNode,
            global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd,
            HashSet<BasicBlock> visited,
            Loops<ReversePostOrder, Forwards>.Node? currentLoop)
        {
            var trueTarget = branch.TrueTarget;
            var falseTarget = branch.FalseTarget;

            if (WebGPU.Backend.WebGPUBackend.VerboseLogging && _isScanKernel)
            {
                AppendLine($"// IF from BB_{block.Id}: merge=BB_{mergeNode?.Id.ToString() ?? "null"} true=BB_{trueTarget.Id} false=BB_{falseTarget.Id}");
                WebGPUBackend.Log($"[CODEGEN] IF BB_{block.Id}: merge=B{mergeNode?.Id.ToString() ?? "null"} true=B{trueTarget.Id} false=B{falseTarget.Id}");
            }

            // An arm that can leave the loop (break / return / continue) before the merge makes this a loop exit: resolved
            // against the whole loop body when it ends (BeginLoopExitIf), not against these arms only.
            bool exitsLoop = currentLoop != null && !_emittingHelperFunction
                && (ArmLeavesLoop(trueTarget, mergeNode, currentLoop) || ArmLeavesLoop(falseTarget, mergeNode, currentLoop));

            if (falseTarget == mergeNode)
            {
                UniformIfSite? ufSite = null;
                var ufCond = exitsLoop ? BeginLoopExitIf(branch.Condition, false, currentLoop)
                    : BeginUniformIf(branch.Condition, false, currentLoop, out ufSite);
                AppendLine($"if ({ufCond}) {{");
                PushIndent();
                PushPhiValues(trueTarget, block);
                GenerateStructuredCodeRecursive(trueTarget, mergeNode, pd, visited, currentLoop);
                PopIndent();
                // When falseTarget == merge, the false path goes directly to merge.
                // We must still push the merge's phi values for this path, otherwise
                // variables that should retain their pre-branch values will stay at
                // their hoisted defaults (e.g., 0.0 instead of pixel coordinates).
                AppendLine("} else {");
                PushIndent();
                PushPhiValues(mergeNode, block);
                PopIndent();
                AppendLine("}");
                EndUniformIf(ufSite);
            }
            else if (trueTarget == mergeNode)
            {
                UniformIfSite? ufSite = null;
                var ufCond = exitsLoop ? BeginLoopExitIf(branch.Condition, true, currentLoop)
                    : BeginUniformIf(branch.Condition, true, currentLoop, out ufSite);
                AppendLine($"if ({ufCond}) {{");
                PushIndent();
                PushPhiValues(falseTarget, block);
                GenerateStructuredCodeRecursive(falseTarget, mergeNode, pd, visited, currentLoop);
                PopIndent();
                // When trueTarget == merge, the true path goes directly to merge.
                // Push the merge's phi values for the true-path (condition was true
                // but negated above, so this else is the "original true" path).
                AppendLine("} else {");
                PushIndent();
                PushPhiValues(mergeNode, block);
                PopIndent();
                AppendLine("}");
                EndUniformIf(ufSite);
            }
            else if (TryEmitShortCircuitAsFlag(block, branch, mergeNode, pd, visited, currentLoop))
            {
            }
            else
            {
                // SHORT-CIRCUIT FIX: For || short-circuit patterns where both
                // branches converge on a shared body block (e.g. if (a || b) { body }),
                // we need to allow the false branch to re-visit blocks that were
                // visited by the true branch. However, we must NOT blindly restore
                // all visited state, as that would cause duplicate code emission in
                // normal if-else branches (breaking the f64 emulation library etc).
                //
                // Strategy: After the true branch, check if the false target has a
                // direct branch to the same block as trueTarget. If so, un-visit
                // that shared target so the false path can emit it too.
                var visitedBeforeTrueBranch = new HashSet<BasicBlock>(visited);

                AppendLine($"if ({(exitsLoop ? BeginLoopExitIf(branch.Condition, false, currentLoop) : Load(branch.Condition).ToString())}) {{");
                PushIndent();
                PushPhiValues(trueTarget, block);
                GenerateStructuredCodeRecursive(trueTarget, mergeNode, pd, visited, currentLoop);
                PopIndent();
                AppendLine("} else {");
                PushIndent();
                PushPhiValues(falseTarget, block);
                // Targeted restore: only un-visit blocks that are shared convergence
                // targets reachable from the false branch. This handles || patterns
                // without duplicating code in normal if-else branches.
                UnvisitSharedTargets(falseTarget, mergeNode, visitedBeforeTrueBranch, visited);
                GenerateStructuredCodeRecursive(falseTarget, mergeNode, pd, visited, currentLoop);
                PopIndent();
                AppendLine("}");
            }
        }

        /// <summary>
        /// A <see cref="global::ILGPU.IR.Values.SwitchBranch"/> (a dense C# switch - case i is
        /// selector value i) in the structured walker, as an if / else-if chain on the selector.
        /// Not a WGSL `switch`: a `break` inside a WGSL case leaves the SWITCH, but an arm that
        /// exits the enclosing loop must break the LOOP. Each arm is handled like an if-branch
        /// target: a back edge is `continue`, a loop exit emits its intermediate blocks and
        /// `break`/`return`, anything else runs up to the switch's merge, which the caller then
        /// continues from. Before this the walker had no SwitchBranch case and simply stopped:
        /// the switch and the rest of the loop body vanished, leaving a `loop {}` that never
        /// advanced its counter.
        /// </summary>
        /// <returns>The block to continue the walk from (the merge), or null.</returns>
        private BasicBlock? EmitStructuredSwitch(
            global::ILGPU.IR.Values.SwitchBranch sw,
            BasicBlock block,
            BasicBlock? stopBlock,
            global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd,
            HashSet<BasicBlock> visited,
            Loops<ReversePostOrder, Forwards>.Node? currentLoop)
        {
            var selector = Load(sw.Condition);
            BasicBlock? mergeNode = pd.GetImmediateDominator(block);
            if (mergeNode == block) mergeNode = null;
            // Same clamp as the IfBranch path: a post-dominator outside the current loop means
            // every arm leaves through continue/break - there is no in-loop merge to run to.
            if (currentLoop != null && mergeNode != null && !currentLoop.Contains(mergeNode))
                mergeNode = stopBlock;

            var visitedBeforeArms = new HashSet<BasicBlock>(visited);
            int caseCount = sw.NumCasesWithoutDefault;
            for (int i = 0; i <= caseCount; i++)
            {
                var target = i < caseCount ? sw.GetCaseTarget(i) : sw.DefaultBlock;
                if (caseCount == 0)
                    AppendLine("{");
                else if (i == 0)
                    AppendLine($"if ({selector} == {i}) {{");
                else if (i < caseCount)
                    AppendLine($"}} else if ({selector} == {i}) {{");
                else
                    AppendLine("} else {");
                PushIndent();
                // Several cases may share a target, or a tail: each arm may re-emit a block
                // another arm already emitted (each arm stops at the merge).
                visited.IntersectWith(visitedBeforeArms);

                if (currentLoop != null && IsLoopHeader(target, currentLoop))
                {
                    PushPhiValues(target, block);
                    AppendLine("continue;");
                }
                else if (currentLoop != null && ExitsLoopTransitively(target, currentLoop, out var exitBlock))
                {
                    EmitBodyBreak(target, exitBlock, block, currentLoop, visited);
                }
                else
                {
                    PushPhiValues(target, block);
                    if (target != mergeNode)
                        GenerateStructuredCodeRecursive(target, mergeNode, pd, visited, currentLoop);
                }
                PopIndent();
            }
            AppendLine("}");
            return mergeNode;
        }

        /// <summary>
        /// For || short-circuit patterns: un-visit the blocks the TRUE branch emitted that the FALSE
        /// branch can also reach before the merge, so the false branch emits them again (with its own
        /// phi copies) instead of finding them "visited" and emitting nothing.
        ///
        /// A block reachable from both arms before their merge is, by definition, a shared convergence
        /// block; a normal if/else has none (its arms only meet AT the merge), so this duplicates code
        /// only where the CFG requires it. The walk therefore follows EVERY edge from the false target,
        /// stopping at the merge and at blocks emitted before this if (loop headers, ancestors).
        ///
        /// It used to follow only edges INTO blocks the true branch had visited, which finds a shared
        /// block one branch down (<c>if (a || b)</c>) but not two: in
        /// <c>if (r2 &gt; den || (r2 == den &amp;&amp; odd)) q++;</c> the false side reaches the increment
        /// through two unvisited tests, so that edge emitted an empty block, its phi copy was lost and
        /// q read its default 0 (WebGPU-only wrong pixels in ILGPU.ML's resample, 2026-09-23). Guarded by
        /// <c>ShortCircuit_SharedBlockPhi_AllEmitters</c>.
        /// </summary>
        private int _shortCircuitFlagCounter;

        /// <summary>
        /// A short-circuit condition (<c>if (a || b) body</c>, <c>if (a &amp;&amp; b) x else body</c>, chains of them) in
        /// Release IL is a chain of branch blocks that each jump to the same shared block. The plain if/else walk
        /// emits that shared block in every arm that reaches it (<see cref="UnvisitSharedTargets"/>), so the body,
        /// loops and all, is copied once per operand, and nested shapes multiply. Lowers the chain to a flag instead,
        /// emitting the shared block once:
        /// <code>
        /// var sc = false;
        /// if (a) { sc = true; } else { if (b) { sc = true; } else { other } }
        /// if (sc) { shared }
        /// </code>
        /// Each edge's phi moves are emitted where the edge is taken (inside the chain), so the shared block and the
        /// other target start with the right values. A chain block's values are in scope wherever SSA allows a use:
        /// the later links, the other target (emitted inside the innermost <c>else</c>) and phi moves.
        /// (2026-11-09, Geordi: Codecs' Vp8 bool decoder Fill, <c>if (x &lt; 0 || bitsLeft != 0) { while (..) }</c>,
        /// emitted its refill loop twice at every inlined call site of the VP9 parse kernel.)
        /// </summary>
        private bool TryEmitShortCircuitAsFlag(
            BasicBlock block,
            global::ILGPU.IR.Values.IfBranch branch,
            BasicBlock? mergeNode,
            global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd,
            HashSet<BasicBlock> visited,
            Loops<ReversePostOrder, Forwards>.Node? currentLoop)
        {
            if (mergeNode == null) return false;

            bool IsArmBlock(BasicBlock b) =>
                b != mergeNode && !visited.Contains(b)
                && (currentLoop == null || (currentLoop.Contains(b) && !IsLoopHeader(b, currentLoop)));

            // an edge can run through a code-free block (a split critical edge) before reaching its real target
            BasicBlock Through(BasicBlock t) =>
                t.Terminator is global::ILGPU.IR.Values.UnconditionalBranch ub && t.Predecessors.Length == 1
                && !HasNonPhiInstructions(t) && IsArmBlock(t) ? ub.Target : t;

            // the arm blocks reachable from `start` without passing the merge, a block emitted before this if, or the
            // current loop's header
            HashSet<BasicBlock> ArmReach(BasicBlock start)
            {
                var reached = new HashSet<BasicBlock>(new BasicBlock.Comparer());
                var work = new Stack<BasicBlock>();
                work.Push(start);
                while (work.Count > 0)
                {
                    var b = work.Pop();
                    if (!IsArmBlock(b) || !reached.Add(b)) continue;
                    foreach (var s in b.Successors)
                        work.Push(s);
                }
                return reached;
            }

            bool ArmsMeetBeforeMerge(BasicBlock sharedArm, BasicBlock otherArm)
            {
                var fromShared = ArmReach(sharedArm);
                foreach (var b in ArmReach(otherArm))
                    if (fromShared.Contains(b)) return true;
                return false;
            }

            for (int side = 0; side < 2; side++)
            {
                var shared = Through(side == 0 ? branch.TrueTarget : branch.FalseTarget);
                var cur = side == 0 ? branch.FalseTarget : branch.TrueTarget;
                if (!IsArmBlock(shared)) continue;

                // the chain: blocks reached only from the previous link, each branching to `shared` or onward
                var chain = new List<BasicBlock>();
                while (cur != shared && IsArmBlock(cur)
                    && cur.Predecessors.Length == 1
                    && cur.Terminator is global::ILGPU.IR.Values.IfBranch cb
                    && (Through(cb.TrueTarget) == shared) != (Through(cb.FalseTarget) == shared))
                {
                    chain.Add(cur);
                    cur = Through(cb.TrueTarget) == shared ? cb.FalseTarget : cb.TrueTarget;
                }
                if (chain.Count == 0) continue;
                var otherEdge = cur;
                var other = Through(cur);

                // `other` is the merge, or the else-arm reached only from the last link
                if (other != mergeNode && (other == shared || other != otherEdge || !IsArmBlock(other) || other.Predecessors.Length != 1))
                    continue;

                // `shared` is entered only from the chain (a loop header's own back edges aside: `while` in Release IL
                // jumps straight to its condition block, so the shared block is often the loop header)
                Loops<ReversePostOrder, Forwards>.Node? sharedLoop = null;
                foreach (var loop in _loops)
                    if (IsLoopHeader(shared, loop)) { sharedLoop = loop; break; }
                var entries = new List<BasicBlock>(chain) { block };
                bool sharedOnlyFromChain = true;
                foreach (var p in shared.Predecessors)
                {
                    bool fromChain = entries.Contains(p)
                        || (p.Predecessors.Length == 1 && entries.Contains(p.Predecessors[0]) && Through(p) == shared);
                    if (!fromChain && !(sharedLoop != null && sharedLoop.Contains(p)))
                    { sharedOnlyFromChain = false; break; }
                }
                if (!sharedOnlyFromChain) continue;

                // The flag form emits `other` inside the chain and `shared` after it, each once, so the two must not meet
                // before the merge. They can: with early returns inside `shared` the if's merge is the function's exit
                // join, and both arms may fall into a common block first (musl's log1pf: `if (a || b) { ..; k = 0 }
                // else if (c) return x;` then `if (k) {..}`). `other`, emitted first, took that block and everything
                // after it as visited; `shared` then emitted only its own phi copies and fell off the end, leaving the
                // result at its default 0 (Data 2026-11-18). Such a CFG goes to the plain if/else walk, which duplicates
                // the common blocks into both arms (UnvisitSharedTargets). Test: ShortCircuit_ArmsConvergeBeforeMerge_AllEmitters.
                if (other != mergeNode && ArmsMeetBeforeMerge(shared, other))
                    continue;

                // the moves of the edge from -> target, and of the pass-through block's own edge when it has one
                void TakeEdge(BasicBlock target, BasicBlock from)
                {
                    PushPhiValues(target, from);
                    var real = Through(target);
                    if (real != target)
                    {
                        visited.Add(target);
                        PushPhiValues(real, target);
                    }
                }

                string flag = $"sc_{_shortCircuitFlagCounter++}";
                AppendLine($"var {flag} : bool = false;");
                int depth = 0;
                var from = block;
                for (int i = 0; ; i++)
                {
                    var fb = (global::ILGPU.IR.Values.IfBranch)from.Terminator!;
                    bool sharedOnTrue = Through(fb.TrueTarget) == shared;
                    var toShared = sharedOnTrue ? fb.TrueTarget : fb.FalseTarget;
                    var onward = sharedOnTrue ? fb.FalseTarget : fb.TrueTarget;
                    AppendLine(sharedOnTrue ? $"if ({Load(fb.Condition)}) {{" : $"if (!{Load(fb.Condition)}) {{");
                    PushIndent();
                    TakeEdge(toShared, from);
                    AppendLine($"{flag} = true;");
                    PopIndent();
                    AppendLine("} else {");
                    PushIndent();
                    depth++;
                    if (i == chain.Count)
                    {
                        TakeEdge(onward, from);
                        // the else arm runs here, inside the chain: it is the only block a chain block's values can
                        // reach besides later links (SSA: the shared block and the merge have other predecessors),
                        // and it excludes the flagged body, so running it before that `if (sc)` changes nothing
                        if (other != mergeNode)
                            GenerateStructuredCodeRecursive(other, mergeNode, pd, visited, currentLoop);
                        break;
                    }
                    var link = chain[i];
                    visited.Add(link);
                    GenerateBasicBlockCode(link);
                    from = link;
                }
                for (; depth > 0; depth--)
                {
                    PopIndent();
                    AppendLine("}");
                }

                AppendLine($"if ({flag}) {{");
                PushIndent();
                GenerateStructuredCodeRecursive(shared, mergeNode, pd, visited, currentLoop);
                PopIndent();
                AppendLine("}");
                return true;
            }
            return false;
        }

        private void UnvisitSharedTargets(BasicBlock falseTarget, BasicBlock? mergeNode,
            HashSet<BasicBlock> visitedBefore, HashSet<BasicBlock> visited)
        {
            // Blocks newly visited by the true branch
            var newlyVisited = new HashSet<BasicBlock>(visited, new BasicBlock.Comparer());
            newlyVisited.ExceptWith(visitedBefore);
            if (newlyVisited.Count == 0) return;

            var toCheck = new Queue<BasicBlock>();
            toCheck.Enqueue(falseTarget);
            var checked_ = new HashSet<BasicBlock>(new BasicBlock.Comparer());

            while (toCheck.Count > 0)
            {
                var bb = toCheck.Dequeue();
                if (!checked_.Add(bb)) continue;
                if (bb == mergeNode) continue;                 // the arms' meeting point: emitted once, after the if
                if (visitedBefore.Contains(bb)) continue;      // emitted before this if (loop header, ancestor)

                if (newlyVisited.Contains(bb))
                {
                    visited.Remove(bb);
                    // Its NewView `let`s were declared inside the TRUE arm's braces; the re-emission in the
                    // false arm is a sibling scope and must declare them again.
                    foreach (var value in bb)
                        if (value.Value is global::ILGPU.IR.Values.NewView nv)
                            _emittedLetBindings.Remove(Load(nv).Name);
                }

                foreach (var succ in bb.Successors)
                    toCheck.Enqueue(succ);
            }
        }

        /// <summary>
        /// Checks if a block is a header of the given loop.
        /// </summary>
        private static bool IsLoopHeader(BasicBlock block, Loops<ReversePostOrder, Forwards>.Node loopNode)
        {
            foreach (var header in loopNode.Headers)
            {
                if (header == block) return true;
            }
            return false;
        }

        /// <summary>True when <paramref name="block"/> is the header of a loop that encloses <paramref name="loopNode"/>.</summary>
        private static bool IsHeaderOfEnclosingLoop(BasicBlock block, Loops<ReversePostOrder, Forwards>.Node loopNode)
        {
            for (var loop = loopNode.Parent; loop != null; loop = loop.Parent)
            {
                if (IsLoopHeader(block, loop)) return true;
            }
            return false;
        }

        /// <summary>
        /// DEBUG IL FIX: Checks if a block contains any non-PHI, non-terminator instructions.
        /// Pure pass-through blocks (containing only PHI values and a terminator) can be
        /// skipped in post-loop exit chain processing since their PHI values were already
        /// handled by the loop's break paths.
        /// </summary>
        /// <summary>
        /// Check if a block reaches a loop header through an unconditional branch chain.
        /// This identifies blocks that are the loop's natural continuation point (back-edge
        /// source), which serves as the in-loop merge point for if-else blocks.
        /// </summary>
        private static bool ReachesHeaderThroughUBChain(BasicBlock block, Loops<ReversePostOrder, Forwards>.Node loop)
        {
            var current = block;
            for (int i = 0; i < 10; i++)
            {
                if (current.Terminator is global::ILGPU.IR.Values.UnconditionalBranch ub)
                {
                    foreach (var header in loop.Headers)
                    {
                        if (ub.Target == header) return true;
                    }
                    if (!loop.Contains(ub.Target)) return false;
                    current = ub.Target;
                }
                else return false; // IfBranch or other — not a simple back-edge chain
            }
            return false;
        }

        private static bool HasNonPhiInstructions(BasicBlock block)
        {
            foreach (var value in block)
            {
                if (value.Value is global::ILGPU.IR.Values.TerminatorValue) continue;
                if (value.Value is PhiValue) continue;
                return true; // Found a real instruction
            }
            return false;
        }

        /// <summary>
        /// DEBUG IL FIX: Checks whether a block exits the loop, either directly
        /// or transitively through a chain of unconditional branches.
        /// 
        /// In Debug builds, Roslyn inserts intermediate basic blocks between
        /// control flow decisions and their actual targets. These blocks contain
        /// only unconditional branches (and sometimes PHI assignments). This
        /// method follows such chains to determine if the eventual destination
        /// is outside the loop.
        /// </summary>
        /// <param name="target">The immediate branch target to check.</param>
        /// <param name="loop">The current loop node.</param>
        /// <param name="exitBlock">The actual exit block (outside the loop), or the target itself if it directly exits.</param>
        /// <returns>True if the target eventually exits the loop.</returns>
        private static bool ExitsLoopTransitively(
            BasicBlock target,
            Loops<ReversePostOrder, Forwards>.Node loop,
            out BasicBlock exitBlock)
        {
            // Fast path: direct exit
            if (!loop.Contains(target))
            {
                exitBlock = target;
                return true;
            }

            // Follow unconditional branch chains through intermediate blocks
            var current = target;
            int maxDepth = 10; // Safety limit to prevent infinite loops
            for (int i = 0; i < maxDepth; i++)
            {
                // Only follow unconditional branches (intermediate pass-through blocks)
                if (current.Terminator is global::ILGPU.IR.Values.UnconditionalBranch uBranch)
                {
                    var next = uBranch.Target;
                    if (!loop.Contains(next))
                    {
                        // Found the exit!
                        exitBlock = next;
                        return true;
                    }
                    current = next;
                }
                else
                {
                    // Hit a conditional branch or other terminator — not a simple chain
                    break;
                }
            }

            exitBlock = target;
            return false;
        }

        /// <summary>
        /// Checks if a block (or chain of unconditional branches from it) leads DIRECTLY
        /// to a ReturnTerminator without passing through any blocks that contain real code.
        /// Only follows empty pass-through blocks (PHI-only + unconditional branch/return).
        /// A block with non-PHI instructions is post-loop code, not a direct return path -
        /// even if it ends with ReturnTerminator.
        /// </summary>
        /// <summary>
        /// The statement for leaving through return exit <paramref name="exit"/> (<see cref="IsReturnExit"/>, its phis
        /// already assigned): <c>return;</c> in the kernel, <c>return value;</c> in a view helper emitted as a function
        /// (<see cref="EmitMonomorphizedHelper"/>), the value taken back along the phi-only chain to the return.
        /// </summary>
        private string ReturnExitStatement(BasicBlock exit)
        {
            if (!_emittingHelperFunction) return "return;";
            var chain = new List<BasicBlock>();
            var current = exit;
            while (current != null && chain.Count < 10)
            {
                chain.Add(current);
                if (current.Terminator is global::ILGPU.IR.Values.ReturnTerminator ret)
                {
                    if (ret.IsVoidReturn) return "return;";
                    var value = ret.ReturnValue.Resolve();
                    // a phi of a later chain block takes the operand of the block before it (the exit's own phis hold
                    // their values already)
                    for (int i = chain.Count - 1; i > 0; i--)
                        if (value is PhiValue phi && phi.BasicBlock == chain[i] && phi.GetValue(chain[i - 1]) is Value incoming)
                            value = incoming.Resolve();
                    return $"return {Load(value)};";
                }
                current = current.Terminator is global::ILGPU.IR.Values.UnconditionalBranch ub ? ub.Target : null;
            }
            throw new InvalidOperationException($"WGSL view helper: return exit {exit} does not reach a return");
        }

        private static bool IsReturnExit(BasicBlock block)
        {
            int limit = 10;
            var current = block;
            while (current != null && limit-- > 0)
            {
                // A block with real instructions is post-loop code, not a direct return.
                // This catches the case where break exits to a block that has post-loop
                // logic (second loop, assignments, stores) before eventually returning.
                if (HasNonPhiInstructions(current))
                    return false;
                if (current.Terminator is global::ILGPU.IR.Values.ReturnTerminator)
                    return true;
                if (current.Terminator is global::ILGPU.IR.Values.UnconditionalBranch ub)
                    current = ub.Target;
                else
                    break;
            }
            return false;
        }

        /// <summary>The block post-loop code starts at: the header's exit target, else the first exit.</summary>
        private BasicBlock? NormalExitOf(Loops<ReversePostOrder, Forwards>.Node loop)
        {
            if (_loopExitInfo.TryGetValue(loop, out var info) && info.NormalExit != null)
                return info.NormalExit;
            return loop.Exits.Length > 0 ? loop.Exits[0] : null;
        }

        /// <summary>
        /// True when leaving <paramref name="loop"/> for <paramref name="exitBlock"/> is a plain `break`: the
        /// block IS the normal exit, or reaches it through blocks with no code (the break scope runs
        /// <paramref name="exitBlock"/>'s own code and pushes phis along the chain - see
        /// <see cref="EmitIntermediateBlocksToExit"/>). Anything else must skip the normal post-loop code.
        /// </summary>
        private bool ExitReachesNormal(BasicBlock exitBlock, Loops<ReversePostOrder, Forwards>.Node loop)
        {
            var normal = NormalExitOf(loop);
            if (normal == null) return true;
            var cur = exitBlock;
            for (int i = 0; i < 10; i++)
            {
                if (cur == normal) return true;
                if (!(cur.Terminator is global::ILGPU.IR.Values.UnconditionalBranch ub)) return false;
                var next = ub.Target;
                if (next == normal) return true;
                if (HasNonPhiInstructions(next)) return false;
                foreach (var l in _loops)
                    if (IsLoopHeader(next, l)) return false;
                cur = next;
            }
            return false;
        }

        /// <summary>
        /// A body branch leaving <paramref name="loop"/>: <paramref name="start"/> is the branch target,
        /// <paramref name="exitBlock"/> the first block outside the loop on its unconditional chain.
        /// </summary>
        private void EmitBodyBreak(BasicBlock start, BasicBlock? exitBlock, BasicBlock source,
            Loops<ReversePostOrder, Forwards>.Node loop, HashSet<BasicBlock> visited)
        {
            var x = exitBlock ?? start;
            if (IsReturnExit(x) || ExitReachesNormal(x, loop))
            {
                EmitIntermediateBlocksToExit(start, x, source, loop, visited);
                AppendLine(IsReturnExit(x) ? ReturnExitStatement(x) : "break;");
                return;
            }
            // Divergent: run the in-loop part of the chain here, hand the destination its phis, and let the
            // post-loop dispatch run the destination itself.
            if (!loop.Contains(start))
            {
                PushPhiValues(start, source);
            }
            else
            {
                var current = start;
                var prev = source;
                for (int i = 0; i < 10; i++)
                {
                    PushPhiValues(current, prev);
                    visited.Add(current);
                    GenerateBasicBlockCode(current);
                    if (!(current.Terminator is global::ILGPU.IR.Values.UnconditionalBranch ub)) break;
                    if (!loop.Contains(ub.Target))
                    {
                        PushPhiValues(ub.Target, current);
                        break;
                    }
                    prev = current;
                    current = ub.Target;
                }
            }
            EmitFlaggedBreak(loop, x);
        }

        private void EmitFlaggedBreak(Loops<ReversePostOrder, Forwards>.Node loop, BasicBlock destination)
        {
            var info = _loopExitInfo[loop];
            int idx = info.Divergent.IndexOf(destination);
            if (idx < 0) { info.Divergent.Add(destination); idx = info.Divergent.Count - 1; }
            AppendLine($"{info.Flag} = {idx + 1};");
            AppendLine("break;");
        }

        /// <summary>
        /// The walker reached <paramref name="block"/>, outside <paramref name="loop"/> (its phis are already
        /// pushed): leave the loop for it. It used to stop emitting here, silently continuing the loop body.
        /// </summary>
        private void EmitExitOfEnclosingLoop(BasicBlock block, Loops<ReversePostOrder, Forwards>.Node loop,
            HashSet<BasicBlock> visited)
        {
            if (IsReturnExit(block)) { AppendLine(ReturnExitStatement(block)); return; }
            if (ExitReachesNormal(block, loop))
            {
                var normal = NormalExitOf(loop);
                if (block != normal && HasNonPhiInstructions(block))
                {
                    GenerateBasicBlockCode(block);
                    visited.Add(block);
                }
                var chain = block;
                for (int i = 0; i < 10 && chain != normal; i++)
                {
                    if (!(chain.Terminator is global::ILGPU.IR.Values.UnconditionalBranch ub)) break;
                    PushPhiValues(ub.Target, chain);
                    chain = ub.Target;
                }
                AppendLine("break;");
                return;
            }
            EmitFlaggedBreak(loop, block);
        }

        /// <summary>
        /// After a loop with divergent exits: destinations outside the enclosing loop leave it too; the rest
        /// run as an if-chain on the flag up to their common post-dominator, which is returned (null: this
        /// walker level is done).
        /// </summary>
        private BasicBlock? EmitDivergentLoopExits(LoopExitInfo info, BasicBlock? normalStart, BasicBlock? stopBlock,
            global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd,
            HashSet<BasicBlock> visited, Loops<ReversePostOrder, Forwards>.Node? enclosing)
        {
            var inner = new List<(BasicBlock Block, int Id)>();
            for (int j = 0; j < info.Divergent.Count; j++)
            {
                var y = info.Divergent[j];
                if (enclosing != null && !enclosing.Contains(y))
                {
                    AppendLine($"if ({info.Flag} == {j + 1}) {{");
                    PushIndent();
                    EmitExitOfEnclosingLoop(y, enclosing, visited);
                    PopIndent();
                    AppendLine("}");
                }
                else inner.Add((y, j + 1));
            }
            if (inner.Count == 0) return normalStart;

            var starts = new List<BasicBlock>();
            if (normalStart != null) starts.Add(normalStart);
            foreach (var (b, _) in inner) starts.Add(b);
            BasicBlock? merge = pd.GetImmediateCommonDominator(starts.ToArray());
            if (enclosing != null && merge != null && !enclosing.Contains(merge)) merge = null;
            // An exit that returns makes the common post-dominator the function's exit, PAST the caller's stop block (the
            // merge of the if this loop sits in). Walking the regions to it ran that merge and the rest of the function
            // inside this arm, and the other arm then stopped at the (now visited) merge: in a function returning a value
            // the other path fell off the end ("missing return at end of function", SpawnDev.Codecs
            // Bc7EncoderGpu.CellCompression: `if (!one) { for (..) { ..; if (best == 0) return 0; } } if (p) {..} return best;`,
            // Geordi 2026-11-10). Stop at the caller's block instead: a region that cannot reach it only returns (it is a
            // dead end, emitted in place), and is un-visited afterwards so the caller's own walk still emits what it shares.
            bool toCallerStop = enclosing == null && stopBlock != null && merge != null && merge != stopBlock
                && merge.Terminator is global::ILGPU.IR.Values.ReturnTerminator && pd.Dominates(merge, stopBlock);
            if (toCallerStop) merge = stopBlock;
            var stopAt = merge ?? stopBlock;
            if (toCallerStop) _returnMerge ??= new SpawnDev.ILGPU.CodeGen.StructuredReturnMerge();

            var baseVisited = new HashSet<BasicBlock>(visited);
            void Region(BasicBlock? start)
            {
                if (start == null || start == stopAt) return;
                var rv = new HashSet<BasicBlock>(baseVisited);
                GenerateStructuredCodeRecursive(start, stopAt, pd, rv, enclosing);
                visited.UnionWith(rv);
                if (toCallerStop && !_returnMerge!.Reaches(start, stopAt!))
                    visited.ExceptWith(_returnMerge.ReturningRegion(start));
            }
            AppendLine($"if ({info.Flag} == 0) {{");
            PushIndent();
            Region(normalStart);
            PopIndent();
            foreach (var (b, id) in inner)
            {
                AppendLine($"}} else if ({info.Flag} == {id}) {{");
                PushIndent();
                Region(b);
                PopIndent();
            }
            AppendLine("}");
            return merge;
        }

        /// <summary>
        /// DEBUG IL FIX: Emits intermediate blocks' instructions and PHI values
        /// along the chain from startBlock to exitBlock.
        /// 
        /// When Debug IL inserts intermediate blocks between a branch and the
        /// loop exit, those blocks may contain PHI assignments that carry values
        /// (like hitT, steps) forward. This method walks the chain, emitting
        /// each block's instructions and pushing PHI values, then finally pushes
        /// PHI values for the exit block itself.
        /// </summary>
        private void EmitIntermediateBlocksToExit(
            BasicBlock startBlock,
            BasicBlock exitBlock,
            BasicBlock sourceBlock,
            Loops<ReversePostOrder, Forwards>.Node currentLoop,
            HashSet<BasicBlock> visited)
        {
            if (!currentLoop.Contains(startBlock))
            {
                // startBlock IS outside the loop — it's in the exit chain.
                // Push PHIs from the source block into this block.
                PushPhiValues(startBlock, sourceBlock);

                // FIX: If this block is NOT the header's exit target (i.e., it's a
                // body-break-specific intermediate block), emit its code inside the
                // break scope and mark it visited. This ensures assignments like
                // `flagged = true` execute only when the break is taken, not
                // unconditionally after the loop.
                // If this IS the header's exit target, skip — it's the shared merge
                // block that should be emitted naturally after the loop.
                var normalExitOfLoop = NormalExitOf(currentLoop);
                if (normalExitOfLoop != null
                    && startBlock != normalExitOfLoop
                    && HasNonPhiInstructions(startBlock))
                {
                    GenerateBasicBlockCode(startBlock);
                    visited.Add(startBlock);
                }

                // Follow the exit chain transitively to find merge-point PHIs.
                // The exit block may be a pass-through (no PHIs) that leads to a
                // MERGE block where the actual PHIs live (multiple exit paths converge).
                // IMPORTANT: Stop at loop headers of parent loops — pushing PHIs there
                // would overwrite parent loop counter values (triple-nested loop regression).
                var exitChain = startBlock;
                int maxChain = 8;
                for (int depth = 0; depth < maxChain; depth++)
                {
                    if (exitChain.Terminator is global::ILGPU.IR.Values.UnconditionalBranch exitUB)
                    {
                        // Stop if the next block is the header of THIS loop or an ENCLOSING one - its PHIs
                        // are handled by that loop's own code generation. Only ancestors: a SIBLING loop
                        // that follows this one is entered from here, and its entry PHIs (e.g. a strided
                        // loop's `i = local_id`) must be pushed now - post-loop processing skips a
                        // pass-through exit block. Stopping at every header dropped that init and every
                        // thread started the next loop at 0 (Cholesky solve, 2026-09-30).
                        bool isEnclosingLoopHeader = false;
                        for (var loop = currentLoop; loop != null && !isEnclosingLoopHeader; loop = loop.Parent)
                        {
                            foreach (var header in loop.Headers)
                            {
                                if (header == exitUB.Target) { isEnclosingLoopHeader = true; break; }
                            }
                        }
                        if (isEnclosingLoopHeader) break;

                        PushPhiValues(exitUB.Target, exitChain);
                        exitChain = exitUB.Target;
                    }
                    else break;
                }
                return;
            }

            // Walk through intermediate blocks, emitting their code and PHI values
            var current = startBlock;
            var prevBlock = sourceBlock;
            int maxDepth = 10;
            for (int i = 0; i < maxDepth; i++)
            {
                // Push PHI values from the previous block into this one
                PushPhiValues(current, prevBlock);
                // Mark visited so we don't re-emit
                visited.Add(current);
                // Emit the block's instructions (excluding terminator)
                GenerateBasicBlockCode(current);

                if (current.Terminator is global::ILGPU.IR.Values.UnconditionalBranch uBranch)
                {
                    var next = uBranch.Target;
                    if (!currentLoop.Contains(next))
                    {
                        // Reached the exit — push PHI values transitively
                        PushPhiValuesTransitive(next, current, currentLoop, visited);
                        return;
                    }
                    prevBlock = current;
                    current = next;
                }
                else
                {
                    // Shouldn't happen given ExitsLoopTransitively passed, but be safe
                    break;
                }
            }
        }

        /// <summary>
        /// Generates a WGSL loop {} construct for a natural loop detected by ILGPU's loop analysis.
        /// The loop header block is emitted first, followed by a break condition check,
        /// then the loop body blocks. This ensures barriers are in uniform control flow.
        /// </summary>
        /// <summary>
        /// Returns the header's exit target block (the first block outside the loop
        /// that the header's normal exit leads to). The caller should use this for
        /// post-loop continuation instead of loopNode.Exits[0], which may point to
        /// a body-break-specific intermediate block.
        /// </summary>
        private BasicBlock? GenerateLoopConstruct(
            BasicBlock headerBlock,
            Loops<ReversePostOrder, Forwards>.Node loopNode,
            BasicBlock? outerStopBlock,
            global::ILGPU.IR.Analyses.Dominators<global::ILGPU.IR.Analyses.ControlFlowDirection.Backwards> pd,
            HashSet<BasicBlock> visited)
        {
            // ═══════════════════════════════════════════════════════════════════
            // IR-Level Uniformity Analysis
            // ═══════════════════════════════════════════════════════════════════
            // Analyze the loop to detect grid-stride patterns and emit semantic
            // markers that the WGSL post-processor can use for precise uniformity
            // transforms. This replaces fragile regex-based detection.
            //
            // Grid-stride loops have paired phi counters:
            //   - Thread counter: initialized from GroupIndexValue (local_id) → NON-UNIFORM
            //   - Group counter: initialized from GridIndexValue (group_id) → UNIFORM
            //
            // By emitting markers with variable names, the post-processor knows
            // exactly which variable to use for the uniform break condition.
            // ═══════════════════════════════════════════════════════════════════

            bool loopHasIRBarriers = UniformityAnalyzer.LoopContainsBarrier(loopNode);

            // ═══════════════════════════════════════════════════════════════════
            // IR-Level Uniformity Analysis — Direct Emission
            // ═══════════════════════════════════════════════════════════════════
            // Classify each phi in the loop header by tracing to its builtin source.
            // Store the results so we can use them at the break emission point to
            // emit a uniform break condition directly — no post-processing needed.
            // ═══════════════════════════════════════════════════════════════════
            
            // Maps phi Value → classification result
            var phiClassifications = new Dictionary<Value, Backend.BuiltinTraceResult>();
            // Maps phi Value → emitted WGSL variable name
            var phiVarNames = new Dictionary<Value, string>();
            // Track identified group/thread counters
            Value groupCounterPhi = null;
            Value threadCounterPhi = null;
            string groupCounterName = null;
            string threadCounterName = null;
            
            if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[UniformityDirect] Analyzing loop header block {headerBlock.Id} ({headerBlock.Count} values, IR barriers={loopHasIRBarriers})");
            
            foreach (var valueEntry in headerBlock)
            {
                if (valueEntry.Value is PhiValue phi)
                {
                    string varName = Load(phi).ToString();
                    
                    if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                        WebGPUBackend.Log($"[UniformityDirect]   Found phi: {varName} with {phi.Nodes.Length} nodes");
                    
                    // Combine ALL phi node results before classifying.
                    var phiResult = BuiltinTraceResult.Unknown;
                    for (int phiIdx = 0; phiIdx < phi.Nodes.Length; phiIdx++)
                    {
                        var resolved = phi.Nodes[phiIdx].Resolve();
                        if (resolved == phi) continue;
                        var traceResult = UniformityAnalyzer.TraceToBuiltinSource(resolved, 8);
                        
                        if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                            WebGPUBackend.Log($"[UniformityDirect]     Node[{phiIdx}] type={resolved.GetType().Name} -> {traceResult}");
                        
                        phiResult = UniformityAnalyzer.CombineTraceResults(phiResult, traceResult);
                    }
                    
                    if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                        WebGPUBackend.Log($"[UniformityDirect]   Phi combined result: {phiResult}");
                    
                    phiClassifications[phi] = phiResult;
                    phiVarNames[phi] = varName;
                    
                    if (phiResult == BuiltinTraceResult.GridIndex ||
                        phiResult == BuiltinTraceResult.GridDimension)
                    {
                        groupCounterPhi = phi;
                        groupCounterName = varName;
                    }
                    else if (phiResult == BuiltinTraceResult.GroupIndex ||
                             phiResult == BuiltinTraceResult.MixedNonUniform)
                    {
                        threadCounterPhi = phi;
                        threadCounterName = varName;
                    }
                }
            }
            
            if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[UniformityDirect] Result: group={groupCounterName ?? "null"}, thread={threadCounterName ?? "null"}");

            // ─── Classify loop type by analyzing the counter increment ───
            // Tile loops (step = GroupDimension / workgroup_size) have uniform
            // iteration counts — all threads break at the same iteration. No
            // synthetic counter needed.
            // Grid-stride loops (step involves GridDimension) DO need the
            // synthetic counter when the loop contains barriers.
            LoopType loopType = LoopType.Unknown;
            if (threadCounterPhi is PhiValue tcPhi)
            {
                loopType = UniformityAnalyzer.ClassifyLoopType(tcPhi, loopNode);
                if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                    WebGPUBackend.Log($"[UniformityDirect] Loop classified as: {loopType}");
            }

            // ─── Pre-loop analysis: determine if synthetic uniform counter is needed ───
            // We must analyze the break condition BEFORE emitting `loop {` so we can
            // emit the synthetic counter initialization before the loop opens.
            //
            // For TILE LOOPS: use a uniform counter derived from the phi's init with
            // GroupIndex (local_invocation_id) stripped. The counter tracks the same
            // iteration pattern as thread 0, and all threads break at the same iteration.
            //
            // For GRID-STRIDE LOOPS: use the existing group_id-based counter.
            bool needsSyntheticGroupCounter = false;
            bool isTileLoopCounter = false;
            string syntheticGroupCounterVar = null;

            var terminator = headerBlock.Terminator;
            if (terminator is global::ILGPU.IR.Values.IfBranch preCheckBranch &&
                threadCounterName != null && groupCounterName == null)
            {
                var condValue = preCheckBranch.Condition.Resolve();
                if (condValue is global::ILGPU.IR.Values.CompareValue preCompare)
                {
                    string preLeftVar = Load(preCompare.Left).ToString();
                    string preRightVar = Load(preCompare.Right).ToString();
                    bool leftIsThread = (preLeftVar == threadCounterName);
                    bool rightIsThread = (preRightVar == threadCounterName);

                    if (leftIsThread || rightIsThread)
                    {
                        string threadType = threadCounterPhi != null ? TypeGenerator[threadCounterPhi.Type] : null;
                        if (threadType == "i32" || threadType == "u32")
                        {
                            bool usedTileCounter = false;

                            if (loopType == LoopType.TileLoop && threadCounterPhi is PhiValue tilePhi)
                            {
                                // ── Tile loop: build uniform counter from phi init ──
                                // The phi init is e.g. base + Group.IdxX + Group.DimX.
                                // Strip GroupIndex to get: base + Group.DimX (uniform).
                                // This tracks thread 0's counter value at each iteration.
                                var initValue = UniformityAnalyzer.FindPhiInitValue(tilePhi, loopNode);
                                string uniformInit = initValue != null
                                    ? UniformityAnalyzer.TryRemoveGroupIndex(initValue, v => Load(v).ToString())
                                    : null;

                                if (uniformInit != null && uniformInit != "")
                                {
                                    needsSyntheticGroupCounter = true;
                                    isTileLoopCounter = true;
                                    syntheticGroupCounterVar = "_uf_tile_iter";
                                    // Declared once at FUNCTION scope (see builtinCopies), assigned here: declaring it at
                                    // its first use put the `var` inside that loop's enclosing block, and a later tile loop
                                    // in a sibling scope assigned an undeclared name (SpawnScene CholeskyKernel, 2026-09-29:
                                    // "no definition in scope for identifier: `_uf_tile_iter`").
                                    _declaredSyntheticCounters.Add(syntheticGroupCounterVar);
                                    AppendLine($"{syntheticGroupCounterVar} = {uniformInit};");
                                    usedTileCounter = true;

                                    if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                                        WebGPUBackend.Log($"[UniformityDirect] TILE LOOP counter: var {syntheticGroupCounterVar} = {uniformInit}");
                                }
                                else if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                                {
                                    WebGPUBackend.Log($"[UniformityDirect] TILE LOOP: failed to decompose init, falling back to grid-stride counter");
                                }
                            }

                            if (!usedTileCounter)
                            {
                                // ── Grid-stride / Unknown / tile fallback: existing behavior ──
                                needsSyntheticGroupCounter = true;
                                syntheticGroupCounterVar = "_uf_group_iter";
                                // Declared once at function scope (see builtinCopies and the tile counter above).
                                _declaredSyntheticCounters.Add(syntheticGroupCounterVar);
                                if (ShouldLinearizeGridX())
                                    AppendLine($"{syntheticGroupCounterVar} = i32(group_id.x + group_id.y * num_workgroups.x);");
                                else
                                    AppendLine($"{syntheticGroupCounterVar} = i32(group_id.x);");

                                if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                                    WebGPUBackend.Log($"[UniformityDirect] SYNTHETIC counter: var {syntheticGroupCounterVar} (linearized={ShouldLinearizeGridX()})");
                            }
                        }
                    }
                }
            }
            
            if (WebGPU.Backend.WebGPUBackend.VerboseLogging && _isScanKernel)
            {
                var exitIds = string.Join(",", loopNode.Exits.Select(e => $"B{e.Id}"));
                AppendLine($"// LOOP header=BB_{headerBlock.Id} exits=[{exitIds}]");
                WebGPUBackend.Log($"[CODEGEN] LOOP header=B{headerBlock.Id} exits=[{exitIds}] outerStop=B{outerStopBlock?.Id}");
            }
            var exitInfo = new LoopExitInfo { Flag = $"_lx{_loopExitFlagCounter}" };
            string exitSentinel = $"/*__LXDECL{_loopExitFlagCounter}__*/";
            _loopExitFlagCounter++;
            exitInfo.SentinelLine = new string(' ', IndentLevel * 4) + exitSentinel + Environment.NewLine;
            exitInfo.NormalExit = loopNode.Exits.Length > 0 ? loopNode.Exits[0] : null;
            _loopExitInfo[loopNode] = exitInfo;
            int exitSentinelPos = Builder.Length;
            AppendLine(exitSentinel);
            AppendLine("loop {");
            PushIndent();

            // ─── Two-pass uniform-break (GEMV grid-stride fix) ───
            // The synthetic uniform break + group/tile counter (init above, increment below) are
            // emitted UNCONDITIONALLY for a thread-dependent loop, but whether the loop's break
            // actually USES the uniform form is decided AFTER the body is emitted: only a loop that
            // contains a barrier needs uniform control flow. We can't know that pre-emission —
            // cooperative-op barriers (Group/Warp Scan/Reduce) are produced by intrinsic HANDLERS at
            // codegen time, not as IR — so we emit a sentinel for the break condition now and patch it
            // from the EMITTED body text once the loop is closed (workgroupBarrier()/storageBarrier()
            // are real text by then, incl. inlined-helper barriers). Barrier-free loops (e.g. a
            // cooperative GEMV's K-tile loop, barriers in the post-loop reduction) keep their natural
            // thread-dependent break instead of being conflated with the group grid-stride counter.
            int _ufBodyStartPos = Builder.Length;
            string _ufBreakSentinel = null;
            string _ufUniformBreak = null;
            string _ufNaturalBreak = null;
            // Non-uniform natural break (no thread-counter replacement exists): the line the broadcast store goes on.
            string _ufPreSentinelLine = null;

            // Emit the header block's body (instructions)
            GenerateBasicBlockCode(headerBlock);

            // Track the header's exit target for post-loop continuation.
            BasicBlock? headerExitTarget = null;

            if (terminator is global::ILGPU.IR.Values.IfBranch headerBranch)
            {
                var trueTarget = headerBranch.TrueTarget;
                var falseTarget = headerBranch.FalseTarget;

                // DEBUG IL FIX: Use transitive exit detection for loop headers too.
                bool trueIsExit = ExitsLoopTransitively(trueTarget, loopNode, out var trueHeaderExit);
                bool falseIsExit = ExitsLoopTransitively(falseTarget, loopNode, out var falseHeaderExit);

                // The header's exit target is the first block outside the loop
                // that the header's normal exit leads to. Used for post-loop
                // continuation (not body-break-specific intermediate blocks).
                headerExitTarget = trueIsExit ? trueTarget : (falseIsExit ? falseTarget : null);
                _currentLoopHeaderExitTarget = headerExitTarget;
                exitInfo.HeaderExit = headerExitTarget;
                if (headerExitTarget != null) exitInfo.NormalExit = headerExitTarget;

                // ─── Uniform break emission ─────────────────────────────────
                // If the break condition uses a non-uniform counter, emit a
                // uniform replacement directly. This avoids the need for
                // post-processing regex.
                // For tile loops: use the tile counter with DIRECT comparison
                // (no * workgroup_size.x scaling — the tile counter already
                // tracks thread 0's absolute position).
                // For grid-stride loops: use the group counter * workgroup_size.
                string breakConditionExpr = null;
                if ((trueIsExit || falseIsExit) && threadCounterName != null)
                {
                    // Check if the condition traces through a comparison
                    // involving the thread counter phi
                    var condValue = headerBranch.Condition.Resolve();
                    if (condValue is global::ILGPU.IR.Values.CompareValue compare)
                    {
                        // Check if either operand traces to a phi we classified
                        string leftVar = Load(compare.Left).ToString();
                        string rightVar = Load(compare.Right).ToString();
                        string compOp = GetCompareOp(compare.Kind);
                        
                        // Determine which side is the thread counter and which is the limit
                        bool leftIsThread = (leftVar == threadCounterName);
                        bool rightIsThread = (rightVar == threadCounterName);
                        
                        if (leftIsThread || rightIsThread)
                        {
                            string limitVar = leftIsThread ? rightVar : leftVar;
                            string uniformExpr = null;

                            if (isTileLoopCounter && syntheticGroupCounterVar != null)
                            {
                                // ── Tile loop: direct comparison ──
                                // The tile counter tracks thread 0's absolute position,
                                // so compare directly against the limit (no scaling).
                                if (leftIsThread)
                                    uniformExpr = $"{syntheticGroupCounterVar} {compOp} {limitVar}";
                                else
                                    uniformExpr = $"{limitVar} {compOp} {syntheticGroupCounterVar}";
                            }
                            else if (groupCounterName != null)
                            {
                                // Has a separate uniform group counter
                                // Use: (groupCounter * workgroup_size) op limit
                                if (leftIsThread)
                                    uniformExpr = $"({groupCounterName} * i32(workgroup_size.x)) {compOp} {limitVar}";
                                else
                                    uniformExpr = $"{limitVar} {compOp} ({groupCounterName} * i32(workgroup_size.x))";
                            }
                            else
                            {
                                // No separate group counter — inject a SYNTHETIC one.
                                // We emit a new variable that uses ONLY uniform builtins
                                // (group_id, num_workgroups, workgroup_size) so the WGSL
                                // validator sees no local_id in the break condition.
                                // GUARD: Only valid for scalar i32 counters (not vec2/vec3)
                                string threadType = threadCounterPhi != null ? TypeGenerator[threadCounterPhi.Type] : null;
                                bool isScalarInt = threadType == "i32" || threadType == "u32";

                                if (isScalarInt)
                                {
                                    // We need the synthetic counter — mark for init and increment
                                    needsSyntheticGroupCounter = true;
                                    syntheticGroupCounterVar = "_uf_group_iter";
                                    if (leftIsThread)
                                        uniformExpr = $"({syntheticGroupCounterVar} * i32(workgroup_size.x)) {compOp} {limitVar}";
                                    else
                                        uniformExpr = $"{limitVar} {compOp} ({syntheticGroupCounterVar} * i32(workgroup_size.x))";
                                }
                                else if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                                {
                                    WebGPUBackend.Log($"[UniformityDirect] SKIP: thread counter {threadCounterName} is {threadType ?? "unknown"}, not scalar i32");
                                }
                            }
                            
                            if (uniformExpr != null)
                            {
                                string origCondVar = Load(headerBranch.Condition).ToString();
                                breakConditionExpr = $"_uf_break_{origCondVar}";
                                AppendLine($"let {breakConditionExpr} = {uniformExpr};");
                                
                                if (WebGPU.Backend.WebGPUBackend.VerboseLogging)
                                    WebGPUBackend.Log($"[UniformityDirect] EMIT uniform break: let {breakConditionExpr} = {uniformExpr}");
                            }
                        }
                    }
                }

                if (trueIsExit)
                {
                    // True branch exits → break when condition is true
                    string _natCond = Load(headerBranch.Condition).ToString();
                    string condExpr;
                    if (breakConditionExpr != null)
                    {
                        // Defer uniform-vs-natural to the post-body barrier scan (see two-pass note).
                        _ufBreakSentinel = $"/*__UFBRK{_ufBreakSentinelCounter++}__*/";
                        _ufUniformBreak = breakConditionExpr;
                        _ufNaturalBreak = _natCond;
                        condExpr = _ufBreakSentinel;
                    }
                    else if (UniformityAnalyzer.DependsOnNonUniformMemory(headerBranch.Condition))
                    {
                        condExpr = BeginNonUniformBreak(out _ufBreakSentinel, out _ufPreSentinelLine);
                        _ufNaturalBreak = _natCond;
                    }
                    else condExpr = _natCond;
                    AppendLine($"if ({condExpr}) {{");
                    PushIndent();
                    EmitIntermediateBlocksToExit(trueTarget, trueHeaderExit, headerBlock, loopNode, visited);
                    AppendLine("break;");
                    PopIndent();
                    AppendLine("}");

                    // False branch is the loop body
                    PushPhiValues(falseTarget, headerBlock);
                    GenerateStructuredCodeRecursive(falseTarget, headerBlock, pd, visited, loopNode);
                }
                else if (falseIsExit)
                {
                    // False branch exits → break when condition is false
                    string _natCond = $"!{Load(headerBranch.Condition)}";
                    string condExpr;
                    if (breakConditionExpr != null)
                    {
                        _ufBreakSentinel = $"/*__UFBRK{_ufBreakSentinelCounter++}__*/";
                        _ufUniformBreak = $"!{breakConditionExpr}";
                        _ufNaturalBreak = _natCond;
                        condExpr = _ufBreakSentinel;
                    }
                    else if (UniformityAnalyzer.DependsOnNonUniformMemory(headerBranch.Condition))
                    {
                        condExpr = BeginNonUniformBreak(out _ufBreakSentinel, out _ufPreSentinelLine);
                        _ufNaturalBreak = _natCond;
                    }
                    else condExpr = _natCond;
                    AppendLine($"if ({condExpr}) {{");
                    PushIndent();
                    EmitIntermediateBlocksToExit(falseTarget, falseHeaderExit, headerBlock, loopNode, visited);
                    AppendLine("break;");
                    PopIndent();
                    AppendLine("}");

                    // True branch is the loop body
                    PushPhiValues(trueTarget, headerBlock);
                    GenerateStructuredCodeRecursive(trueTarget, headerBlock, pd, visited, loopNode);
                }
                else
                {
                    // Both branches stay in the loop — emit if/else inside loop.
                    // When the two arms REJOIN inside the loop (a diamond at the top of the body, for example the
                    // `if (state.Count < 0) Fill(...)` at the start of every Vp8 BoolDecoder.DecodeBool in a
                    // `while (true)`), they must be emitted like any other if/else: arms up to the merge, then the
                    // merge once. Emitting each arm as an independent subtree gave the arm walked FIRST the whole
                    // shared tail (the decode math and the rest of the body) and the other arm nothing: the shared
                    // blocks were already visited, so the refill arm ended the loop body without the tail and the
                    // next iteration took the same refill path with unchanged state - an infinite loop, which the
                    // browser reports as DXGI_ERROR_DEVICE_HUNG (SpawnDev.Codecs Vp8CoefBlockDecoderGpu, 2026-10-22).
                    var headerMerge = ComputeIfMergeNode(headerBlock, trueTarget, falseTarget, headerBlock, pd, loopNode);
                    if (headerMerge != null && headerMerge != headerBlock && loopNode.Contains(headerMerge))
                    {
                        EmitIfElseArms(headerBlock, headerBranch, headerMerge, pd, visited, loopNode);
                        GenerateStructuredCodeRecursive(headerMerge, headerBlock, pd, visited, loopNode);
                    }
                    else
                    {
                        AppendLine($"if ({Load(headerBranch.Condition)}) {{");
                        PushIndent();
                        PushPhiValues(trueTarget, headerBlock);
                        GenerateStructuredCodeRecursive(trueTarget, headerBlock, pd, visited, loopNode);
                        PopIndent();
                        AppendLine("} else {");
                        PushIndent();
                        PushPhiValues(falseTarget, headerBlock);
                        GenerateStructuredCodeRecursive(falseTarget, headerBlock, pd, visited, loopNode);
                        PopIndent();
                        AppendLine("}");
                    }
                }
            }
            else if (terminator is global::ILGPU.IR.Values.UnconditionalBranch uBranch)
            {
                // Unconditional branch in header — emit body, loop continues implicitly
                PushPhiValues(uBranch.Target, headerBlock);
                GenerateStructuredCodeRecursive(uBranch.Target, headerBlock, pd, visited, loopNode);
            }
            else if (terminator is global::ILGPU.IR.Values.SwitchBranch headerSwitch)
            {
                // A header that ends in a switch (a do-while whose body starts with an inlined switch helper,
                // libopus icwrs + CELT_PVQ_U_ROW): its arms are the body's first branches. Emit them like any
                // switch in the body, then the rest of the body from their merge. This case was missing: the
                // header's switch and the rest of the body were dropped, leaving `loop { }` with no exit (Tint:
                // "loop does not exit"; SpawnDev.Codecs CeltEncoderGpu BandsKernel, 2026-10-29).
                var next = EmitStructuredSwitch(headerSwitch, headerBlock, headerBlock, pd, visited, loopNode);
                if (next != null && next != headerBlock)
                    GenerateStructuredCodeRecursive(next, headerBlock, pd, visited, loopNode);
            }
            else
            {
                throw new NotSupportedException(
                    $"WGSL structured codegen: unhandled loop header terminator {terminator?.GetType().Name ?? "null"} in {Method.Name}.");
            }

            // If we used a synthetic counter, emit its increment
            // at the end of the loop body (before PopIndent/closing brace).
            if (needsSyntheticGroupCounter && syntheticGroupCounterVar != null)
            {
                if (isTileLoopCounter)
                {
                    // Tile loop: step by workgroup_size (same as the actual loop step)
                    AppendLine($"{syntheticGroupCounterVar} = {syntheticGroupCounterVar} + i32(workgroup_size.x);");
                }
                else
                {
                    // Grid-stride: step by num_workgroups
                    if (ShouldLinearizeGridX())
                        AppendLine($"{syntheticGroupCounterVar} = {syntheticGroupCounterVar} + i32(num_workgroups.x * num_workgroups.y);");
                    else
                        AppendLine($"{syntheticGroupCounterVar} = {syntheticGroupCounterVar} + i32(num_workgroups.x);");
                }
            }

            PopIndent();
            AppendLine("}");

            // ─── Two-pass uniform-break resolution ───
            // Body fully emitted. Patch the deferred break sentinel from the ACTUAL emitted body:
            // a loop that contains a barrier (workgroupBarrier/storageBarrier — incl. ones from
            // inlined cooperative-op helpers, which are real text by now) keeps the synthetic UNIFORM
            // break (so the barrier stays in uniform control flow); a barrier-free loop reverts to its
            // NATURAL thread-dependent break (fixes the GEMV K-loop conflation). The unconditionally
            // emitted synthetic counter/let are harmless (written-but-unread) when the natural break wins.
            // These patches scan only the text from this loop's start (no earlier text changes while a loop body is
            // emitted) and never copy the body into a string: replacing in the whole builder and copying each loop's
            // body made WGSL generation quadratic - 9.6 GB allocated for a 9 M-character kernel, and an
            // OutOfMemoryException in the browser (2026-10-25, SpawnDev.Codecs VP8/VP9 entropy and transcode kernels).
            ResolveLoopExitIfs(loopNode, _ufBodyStartPos);
            if (_ufBreakSentinel != null)
            {
                bool _ufLoopHasBarrier = BuilderContainsFrom(_ufBodyStartPos, "workgroupBarrier(")
                    || BuilderContainsFrom(_ufBodyStartPos, "storageBarrier(");
                if (_ufPreSentinelLine != null)
                {
                    // No thread-counter replacement exists and the break depends on a memory load or shuffle, which the
                    // validator treats as non-uniform. With a barrier in the body (incl. the shared-memory warp-shuffle
                    // emulation's) take the decision from invocation 0 through workgroupUniformLoad: the barriers then
                    // sit in uniform control flow. A loop that needs a barrier already has to leave the loop together.
                    if (_ufLoopHasBarrier)
                    {
                        string indent = new string(' ', _ufPreSentinelLine.Length - _ufPreSentinelLine.TrimStart(' ').Length);
                        ReplaceFrom(_ufBodyStartPos, _ufPreSentinelLine,
                            indent + $"if (local_index == 0u) {{ _uf_break_flag = select(0u, 1u, {_ufNaturalBreak}); }}" + Environment.NewLine);
                        ReplaceFrom(_ufBodyStartPos, _ufBreakSentinel, "workgroupUniformLoad(&_uf_break_flag) != 0u");
                    }
                    else
                    {
                        ReplaceFrom(_ufBodyStartPos, _ufPreSentinelLine, "");
                        ReplaceFrom(_ufBodyStartPos, _ufBreakSentinel, _ufNaturalBreak);
                    }
                }
                else
                    ReplaceFrom(_ufBodyStartPos, _ufBreakSentinel, _ufLoopHasBarrier ? _ufUniformBreak : _ufNaturalBreak);
            }

            // Divergent exits: declare the flag in the scope enclosing the loop (the post-loop dispatch reads it);
            // otherwise drop the sentinel line so loops without them emit exactly as before.
            ReplaceFrom(exitSentinelPos, exitInfo.SentinelLine, exitInfo.Divergent.Count > 0
                ? new string(' ', exitInfo.SentinelLine.Length - exitSentinel.Length - Environment.NewLine.Length)
                    + $"var {exitInfo.Flag} : i32 = 0;" + Environment.NewLine
                : "");

            _currentLoopHeaderExitTarget = null;
            return headerExitTarget;
        }


        /// <summary>
        /// Starts a loop break whose condition WGSL cannot prove uniform and the thread-counter transforms did not
        /// replace: emits a placeholder line (the broadcast store of invocation 0's decision goes there) and returns
        /// the sentinel for the condition. <c>GenerateLoopConstruct</c> resolves both once the body shows whether the
        /// loop contains a barrier.
        /// </summary>
        /// <summary>
        /// Replaces <paramref name="sentinel"/> with <paramref name="replacement"/> in the text from
        /// <paramref name="fromPos"/> on, falling back to the whole builder if it is not there (the replacement
        /// and the sentinel always differ in length, so an unchanged length means nothing was replaced).
        /// </summary>
        private void ReplaceFrom(int fromPos, string sentinel, string replacement)
        {
            if (fromPos > Builder.Length) fromPos = Builder.Length;
            int lengthBefore = Builder.Length;
            Builder.Replace(sentinel, replacement, fromPos, Builder.Length - fromPos);
            if (Builder.Length == lengthBefore && sentinel.Length != replacement.Length)
                Builder.Replace(sentinel, replacement);
        }

        /// <summary>
        /// True when the text from <paramref name="fromPos"/> on contains <paramref name="needle"/>, scanned chunk
        /// by chunk without copying the range into a string.
        /// </summary>
        private bool BuilderContainsFrom(int fromPos, string needle)
        {
            int keep = needle.Length - 1;
            string carry = "";
            int pos = 0;
            foreach (var chunk in Builder.GetChunks())
            {
                var span = chunk.Span;
                int chunkStart = pos;
                pos += span.Length;
                if (pos <= fromPos) continue;
                var part = span.Slice(Math.Max(0, fromPos - chunkStart));
                // A match that straddles the previous chunk and this one
                if (carry.Length > 0)
                {
                    string joined = string.Concat(carry.AsSpan(), part.Slice(0, Math.Min(part.Length, keep)));
                    if (joined.Contains(needle, StringComparison.Ordinal)) return true;
                }
                if (part.IndexOf(needle.AsSpan(), StringComparison.Ordinal) >= 0) return true;
                // Keep the last needle.Length - 1 characters for the next chunk
                if (part.Length >= keep)
                {
                    carry = part.Slice(part.Length - keep).ToString();
                }
                else
                {
                    string tail = carry + part.ToString();
                    carry = tail.Length > keep ? tail.Substring(tail.Length - keep) : tail;
                }
            }
            return false;
        }

        private string BeginNonUniformBreak(out string breakSentinel, out string preSentinelLine)
        {
            string id = (_ufBreakSentinelCounter++).ToString();
            breakSentinel = $"/*__UFBRK{id}__*/";
            string pre = $"/*__UFPRE{id}__*/";
            preSentinelLine = new string(' ', IndentLevel * 4) + pre + Environment.NewLine;
            AppendLine(pre);
            return breakSentinel;
        }

        /// <summary>An `if` whose condition may be taken from invocation 0 (see <see cref="BeginUniformIf"/>).</summary>
        private sealed record UniformIfSite(int Id, int StartPos, string PreLine, string Sentinel, string NaturalCondition, bool InLoop);

        private int _ufIfCounter;
        private readonly List<UniformIfSite> _ufGuardSites = new();

        /// <summary>
        /// The condition text for an `if` about to be emitted. A condition that reads memory only at group-uniform
        /// addresses (a kernel view at an index built from parameters, group ids and constants - <c>if (n &lt; N)</c> with
        /// <c>N = p[2]</c>) is uniform in fact, but Tint treats every load from read_write storage as non-uniform, so a
        /// barrier inside the `if` was rejected ("'workgroupBarrier' must only be called from uniform control flow";
        /// ILGPU.ML's Q4_K GEMV, gated off WebGPU since 2026-10-19). Such a condition gets a sentinel here; after the
        /// arms are emitted, <see cref="EndUniformIf"/> takes it from invocation 0 through workgroupUniformLoad when an arm
        /// contains a barrier (or a nested broadcast), and puts the plain condition back otherwise. Same scheme as the loop
        /// break flag (BeginNonUniformBreak). A barrier inside the `if` already requires the condition to be the same for
        /// every thread of the group on every backend, so taking invocation 0's value changes no correct kernel.
        /// </summary>
        private string BeginUniformIf(global::ILGPU.IR.Value condition, bool negate, Loops<ReversePostOrder, Forwards>.Node? currentLoop, out UniformIfSite? site)
        {
            string natural = (negate ? "!" : "") + Load(condition);
            site = null;
            if (_emittingHelperFunction || !UniformityAnalyzer.NeedsUniformBroadcast(condition))
                return natural;
            int id = _ufIfCounter++;
            string pre = $"/*__UFIFPRE{id}__*/";
            string preLine = new string(' ', IndentLevel * 4) + pre + Environment.NewLine;
            int start = Builder.Length;
            AppendLine(pre);
            site = new UniformIfSite(id, start, preLine, $"/*__UFIF{id}__*/", natural, currentLoop != null);
            return site.Sentinel;
        }

        /// <summary>
        /// True when a path from <paramref name="arm"/> that does not pass <paramref name="merge"/> leaves the current iteration
        /// of <paramref name="loop"/>: reaches a block outside the loop (a break), the loop's header (a continue) or a return.
        /// </summary>
        private static bool ArmLeavesLoop(BasicBlock arm, BasicBlock? merge, Loops<ReversePostOrder, Forwards>.Node loop)
        {
            if (arm == merge) return false;
            var seen = new HashSet<BasicBlock>(new BasicBlock.Comparer()) { arm };
            var work = new Stack<BasicBlock>();
            work.Push(arm);
            while (work.Count > 0)
            {
                var block = work.Pop();
                if (!loop.Contains(block) || block.Terminator is global::ILGPU.IR.Values.ReturnTerminator) return true;
                foreach (var succ in block.Successors)
                {
                    if (succ == merge) continue;
                    foreach (var header in loop.Headers)
                        if (succ == header) return true;
                    if (seen.Add(succ)) work.Push(succ);
                }
            }
            return false;
        }

        /// <summary>The mid-body break / continue sites of each loop being emitted (see <see cref="BeginLoopExitIf"/>).</summary>
        private readonly Dictionary<Loops<ReversePostOrder, Forwards>.Node, List<UniformIfSite>> _loopExitIfSites = new();

        /// <summary>
        /// The condition text of a break, return or continue in the MIDDLE of a loop body (<c>if (s == maxS) break;</c>). If
        /// the loop body contains a barrier, leaving (or skipping the rest of) the iteration on a value Tint calls non-uniform
        /// (any load from read_write storage) puts every later barrier of the loop in non-uniform control flow, and Tint
        /// rejects the module ("'workgroupBarrier' must only be called from uniform control flow"). Only the loop HEADER's
        /// exit had the uniform flag (BeginNonUniformBreak); a mid-body one was emitted plain, so Codecs' four VP8L group
        /// kernels never ran on browser WebGPU (Geordi 2026-12-08, Dawn/Tint offline). The site is resolved when the loop
        /// body is complete (<see cref="ResolveLoopExitIfs"/>): from invocation 0 through workgroupUniformLoad if the loop
        /// has a barrier anywhere (before or after the exit), the plain condition otherwise.
        /// </summary>
        private string BeginLoopExitIf(global::ILGPU.IR.Value condition, bool negate, Loops<ReversePostOrder, Forwards>.Node? loop)
        {
            var text = BeginUniformIf(condition, negate, loop, out var site);
            if (site != null && loop != null)
            {
                if (!_loopExitIfSites.TryGetValue(loop, out var list))
                    _loopExitIfSites[loop] = list = new List<UniformIfSite>();
                list.Add(site);
            }
            return text;
        }

        /// <summary>Resolves the loop-exit sites of <paramref name="loop"/> against its whole body (which starts at
        /// <paramref name="bodyStart"/>): a barrier anywhere in it makes every such exit uniform.</summary>
        private void ResolveLoopExitIfs(Loops<ReversePostOrder, Forwards>.Node loop, int bodyStart)
        {
            if (!_loopExitIfSites.Remove(loop, out var sites)) return;
            foreach (var site in sites)
                EndUniformIf(site with { StartPos = bodyStart });
        }

        /// <summary>Resolves the `if` begun by <see cref="BeginUniformIf"/>, once its arms are emitted.</summary>
        private void EndUniformIf(UniformIfSite? site)
        {
            if (site == null) return;
            bool needsUniform = BuilderContainsFrom(site.StartPos, "workgroupBarrier(")
                || BuilderContainsFrom(site.StartPos, "storageBarrier(")
                || BuilderContainsFrom(site.StartPos, "workgroupUniformLoad(");
            if (!needsUniform)
            {
                ReplaceFrom(site.StartPos, site.PreLine, "");
                ReplaceFrom(site.StartPos, site.Sentinel, site.NaturalCondition);
                return;
            }
            string indent = new string(' ', site.PreLine.Length - site.PreLine.TrimStart(' ').Length);
            string flag = $"_uf_if_{site.Id}";
            // In a loop the same flag is written again next iteration: a barrier first, so no thread is still reading
            // the previous value when invocation 0 overwrites it. (Outside a loop the site runs once.)
            string replacement = (site.InLoop ? indent + "workgroupBarrier();" + Environment.NewLine : "")
                + indent + $"if (local_index == 0u) {{ {flag} = select(0u, 1u, {site.NaturalCondition}); }}" + Environment.NewLine;
            ReplaceFrom(site.StartPos, site.PreLine, replacement);
            ReplaceFrom(site.StartPos, site.Sentinel, $"workgroupUniformLoad(&{flag}) != 0u");
        }

        // Uniformity analysis methods extracted to UniformityAnalyzer.cs (Phase 1.3)

    }

}
