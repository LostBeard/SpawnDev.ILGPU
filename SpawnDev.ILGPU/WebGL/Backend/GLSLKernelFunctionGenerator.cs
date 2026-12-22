using System.Diagnostics.CodeAnalysis;
// ---------------------------------------------------------------------------------------
//                                 SpawnDev.ILGPU.WebGL
//                        Copyright (c) 2024 SpawnDev Project
//
// File: GLSLKernelFunctionGenerator.cs
//
// Generates GLSL ES 3.0 vertex shader code for kernel entry points.
// Uses Transform Feedback to capture output buffers and gl_VertexID for invocation index.
// Parameters are passed via Uniform Buffer Objects (UBOs) for scalars and
// Texture Buffer Objects (TBOs) for array data.
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Backends;
using global::ILGPU.Backends.EntryPoints;
using global::ILGPU.IR;
using global::ILGPU.IR.Analyses;
using global::ILGPU.IR.Analyses.ControlFlowDirection;
using global::ILGPU.IR.Analyses.TraversalOrders;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;
using System.Text;

namespace SpawnDev.ILGPU.WebGL.Backend
{
    /// <summary>
    /// Generates GLSL ES 3.0 vertex shader code for kernel (entry point) functions.
    /// Transform Feedback captures output varyings; gl_VertexID provides the invocation index.
    /// </summary>
    internal sealed class GLSLKernelFunctionGenerator : GLSLCodeGenerator
    {
        /// <summary>
        /// The precision qualifier for a scalar uniform of <paramref name="glslType"/>, with its trailing space - none for
        /// <c>bool</c>: GLSL ES 3.00 allows precision only on float/int/sampler types, and "uniform highp bool" fails to compile
        /// ("'bool' : illegal type for precision qualifier"), so every kernel with a bool scalar parameter failed on WebGL
        /// (found 2026-10-01 by BoolScalarParam_TrueAndFalse_Arrive).
        /// </summary>
        private static string GlslUniformPrecision(string glslType) => glslType.StartsWith("bool") || glslType.StartsWith("bvec") ? "" : "highp ";

        #region Fields

        private readonly EntryPoint EntryPoint;
        private readonly AllocaKindInformation SharedAllocations;
        private readonly AllocaKindInformation DynamicSharedAllocations;

        // Emulated 64-bit parameter tracking
        private readonly HashSet<int> _emulatedF64Params = new();
        private readonly HashSet<int> _emulatedI64Params = new();
        private readonly Dictionary<string, (int ParamIndex, bool IsF64)> _emulatedVarMappings = new();

        // Cross-block pointer fix
        private readonly HashSet<Value> _crossBlockPointers = new();
        private readonly Dictionary<string, string> _crossBlockPointerExprs = new();

        // Output buffer detection: only params with Store targets get TF varyings
        private readonly HashSet<int> _outputParamIndices = new();
        // Multi-store TF: count of Store operations per output buffer (detected in pre-analysis)
        private readonly Dictionary<int, int> _outputStoreCount = new();
        // Multi-store TF: runtime counter for assigning store slots during code generation
        private readonly Dictionary<int, int> _currentStoreSlot = new();
        // Slot already given to a store address (same key as the store-count pre-scan). The structured emitter can emit
        // one IR store in two branches; the second copy must reuse the first copy's slot. A plain sequential counter gave
        // it slot N of N, which has no varying, so the store was silently dropped (a view written in an early-return
        // block emitted twice; test BackendTestBase.PointerAlias_ViewStoredInTwoBranches_DeclaredOnce, 2026-09-29).
        private readonly Dictionary<(int ParamIndex, string Key), int> _storeSlotByKey = new();

        /// <summary>
        /// One store SITE of an output buffer (a distinct element address expression): its slot, and its element address
        /// split into a dynamic part (<see cref="BaseSignature"/>) plus <see cref="Const"/>. Sites of one buffer with the
        /// same dynamic part share a GROUP and one base varying; the value of site s lands at base + Const
        /// (Plans/webgl-store-addresses-2026-10-26.md).
        /// </summary>
        private sealed class StoreSite
        {
            public string Key = "";
            public string BaseSignature = "";
            public long Const;
            public int Slot;
            public int Group;
            /// <summary>GLSL type of the stored value: the type of the site's forwarding shadow.</summary>
            public string ValueType = "";
            /// <summary>The dynamic part of the address is the same in every place of the thread (see <see cref="IsThreadInvariant"/>).</summary>
            public bool Invariant;
            /// <summary>Every IR store of this site: its block and position in the block.</summary>
            public readonly List<(BasicBlock Block, int Pos)> Stores = new();
        }

        /// <summary>Position of each IR value in its block (filled by <see cref="AnalyzeOutputBuffers"/>).</summary>
        private readonly Dictionary<Value, int> _valuePositions = new();
        /// <summary>Block -> the blocks reachable from it in one or more steps.</summary>
        private readonly Dictionary<BasicBlock, HashSet<BasicBlock>> _reachableFrom = new();

        private HashSet<BasicBlock> ReachableFrom(BasicBlock block)
        {
            if (_reachableFrom.TryGetValue(block, out var set)) return set;
            set = new HashSet<BasicBlock>();
            var work = new Stack<BasicBlock>();
            foreach (var succ in block.Successors) work.Push(succ);
            while (work.Count > 0)
            {
                var b = work.Pop();
                if (!set.Add(b)) continue;
                foreach (var succ in b.Successors) work.Push(succ);
            }
            return _reachableFrom[block] = set;
        }

        /// <summary>True when a store of <paramref name="site"/> can run before <paramref name="load"/> in one thread.</summary>
        private bool SiteMayPrecede(StoreSite site, Value load)
        {
            var lb = load.BasicBlock;
            if (lb == null || !_valuePositions.TryGetValue(load, out int lp) || site.Stores.Count == 0) return true;
            foreach (var (block, pos) in site.Stores)
                if (block == lb && pos < lp || ReachableFrom(block).Contains(lb))
                    return true;
            return false;
        }

        /// <summary>
        /// Outputs with ONE store site, at the thread's own element (`out[idx]` of a 1D auto-grouped kernel), stored as a
        /// plain 32-bit value: no base or mask varying. Their value varying starts as the element's current value, so a
        /// thread that does not store writes that value back, and the readback places vertex v at element v. The two
        /// store-address varyings tripled the transform feedback a dispatch reads back: the WebGL 1.4M-key radix sort
        /// took 24.8 s on 5.4.7-local.6 against 11.1 s on 5.4.6 (getBufferSubData 11.9 s of 800 dispatches, 3 varyings).
        /// </summary>
        private readonly HashSet<int> _ownElementOutputs = new();

        private bool IsOwnElementCandidate(int key)
        {
            if (EntryPoint.IndexType != IndexType.Index1D) return false;
            if (!_storeSites.TryGetValue(key, out var sites) || sites.Count != 1) return false;
            var site = sites[0];
            if (site.BaseSignature != "+p0" || site.Const != 0) return false;
            // A 32-bit element (int, uint, float): the sub-word, 64-bit and struct sets are not filled yet at step 1.7.
            var param = Method.Parameters.FirstOrDefault(p => p.Index == key);
            if (param == null || UnwrapType(param.ParameterType) is not PrimitiveType element
                || element.BasicValueType is not (BasicValueType.Int32 or BasicValueType.Float32))
                return false;
            if (key >= 1000 || _subWordParams.ContainsKey(key) || _structFieldCounts.ContainsKey(key)
                || _emulatedF64Params.Contains(key) || _emulatedI64Params.Contains(key) || _atomicParamIndices.Contains(key))
                return false;
            return site.ValueType is "int" or "uint" or "float";
        }

        /// <summary>True when output <paramref name="key"/> has store-site bookkeeping (address varyings or own element).</summary>
        private bool HasStoreSiteState(int key) => _storeBaseVaryings.ContainsKey(key) || _ownElementOutputs.Contains(key);

        /// <summary>Output buffer key -> its store sites in IR order (index = slot).</summary>
        private readonly Dictionary<int, List<StoreSite>> _storeSites = new();
        /// <summary>Output buffer key -> its store groups' base varying names (index = group).</summary>
        private readonly Dictionary<int, List<string>> _storeBaseVaryings = new();
        /// <summary>Output buffer key -> its stored-mask word varying names (word w holds sites 32w..32w+31).</summary>
        private readonly Dictionary<int, List<string>> _storeMaskVaryings = new();

        /// <summary>The key of a store target, shared by the analysis and <see cref="GetStoreSlot"/>.</summary>
        private static string StoreSiteKey(Value target) =>
            target is LoadElementAddress lea ? $"{lea.Source}[{lea.Offset}]" : target.ToString();

        /// <summary>The view under any alignment hints (<c>AsAligned</c>): the same view.</summary>
        private static Value StripAlignmentHints(Value view)
        {
            var current = view.Resolve();
            while (current is AsAligned aligned)
                current = aligned.Source.Resolve();
            return current;
        }

        /// <summary>
        /// Splits a store target's element address (the element index plus every sub-view offset of its chain) into
        /// its dynamic part, as a signature of the IR values it adds and subtracts, and a constant.
        /// </summary>
        private static (string Signature, long Const) StoreAddressSplit(Value target)
        {
            var dyn = new List<string>();
            long constant = 0;
            if (target is LoadElementAddress lea)
            {
                SplitAffine(lea.Offset, 1, dyn, ref constant, 0);
                var source = StripAlignmentHints(lea.Source);
                while (source is SubViewValue sv)
                {
                    SplitAffine(sv.Offset, 1, dyn, ref constant, 0);
                    source = StripAlignmentHints(sv.Source);
                }
            }
            else
                dyn.Add("+" + target);
            dyn.Sort(StringComparer.Ordinal);
            return (string.Join(",", dyn), constant);
        }

        private static void SplitAffine(Value value, int sign, List<string> dyn, ref long constant, int depth)
        {
            value = value.Resolve();
            if (depth < 32)
            {
                if (value is PrimitiveValue pv
                    && (pv.BasicValueType == BasicValueType.Int32 || pv.BasicValueType == BasicValueType.Int64))
                {
                    constant += sign * (pv.BasicValueType == BasicValueType.Int64 ? pv.Int64Value : pv.Int32Value);
                    return;
                }
                if (value is BinaryArithmeticValue bin
                    && (bin.Kind == BinaryArithmeticKind.Add || bin.Kind == BinaryArithmeticKind.Sub))
                {
                    SplitAffine(bin.Left, sign, dyn, ref constant, depth + 1);
                    SplitAffine(bin.Right, bin.Kind == BinaryArithmeticKind.Sub ? -sign : sign, dyn, ref constant, depth + 1);
                    return;
                }
                if (value is ConvertValue cv
                    && (cv.BasicValueType == BasicValueType.Int32 || cv.BasicValueType == BasicValueType.Int64)
                    && (cv.Value.BasicValueType == BasicValueType.Int32 || cv.Value.BasicValueType == BasicValueType.Int64))
                {
                    SplitAffine(cv.Value, sign, dyn, ref constant, depth + 1);
                    return;
                }
            }
            dyn.Add((sign < 0 ? "-" : "+") + CanonicalTerm(value, 0));
        }

        /// <summary>
        /// A structural key for a dynamic address term: pure arithmetic, conversions, constants and parameters compare by
        /// what they compute (each store site of `out[i * 4 + k]` has its own `i * 4` node, and all of them must share
        /// one base varying), everything else (loads, phis, calls) by identity.
        /// </summary>
        private static string CanonicalTerm(Value value, int depth)
        {
            value = value.Resolve();
            if (depth > 24) return value.ToString();
            switch (value)
            {
                case PrimitiveValue pv:
                    return $"c{pv.BasicValueType}:{pv.RawValue}";
                case global::ILGPU.IR.Values.Parameter p:
                    return $"p{p.Index}";
                case BinaryArithmeticValue bin:
                    return $"{bin.Kind}({CanonicalTerm(bin.Left, depth + 1)},{CanonicalTerm(bin.Right, depth + 1)})";
                case UnaryArithmeticValue un:
                    return $"{un.Kind}({CanonicalTerm(un.Value, depth + 1)})";
                case ConvertValue cv:
                    return $"cv{cv.BasicValueType}({CanonicalTerm(cv.Value, depth + 1)})";
                case GetField gf when gf.ObjectValue.Resolve() is global::ILGPU.IR.Values.Parameter:
                    return $"f{gf.FieldSpan.Index}({CanonicalTerm(gf.ObjectValue, depth + 1)})";
                case DeviceConstantValue dc:
                    return $"{dc.GetType().Name}{(dc is DeviceConstantDimensionValue d3 ? d3.Dimension.ToString() : "")}";
                default:
                    return value.ToString();
            }
        }

        /// <summary>
        /// True when every term of an element address (index and sub-view offsets) is built only from constants,
        /// parameters and device constants, so it has one value in the whole thread. Two such addresses with the same
        /// <see cref="StoreAddressSplit"/> signature differ by exactly their constants. A term compared by identity (a
        /// load, a phi) can change between loop iterations, so equal signatures prove nothing there.
        /// </summary>
        private static bool IsAddressThreadInvariant(Value target)
        {
            target = target.Resolve();
            if (target is not LoadElementAddress lea) return false;
            if (!IsThreadInvariant(lea.Offset, 0)) return false;
            var source = StripAlignmentHints(lea.Source);
            while (source is SubViewValue sv)
            {
                if (!IsThreadInvariant(sv.Offset, 0)) return false;
                source = StripAlignmentHints(sv.Source);
            }
            return true;
        }

        private static bool IsThreadInvariant(Value value, int depth)
        {
            value = value.Resolve();
            if (depth > 24) return false;
            switch (value)
            {
                case PrimitiveValue:
                case global::ILGPU.IR.Values.Parameter:
                case DeviceConstantValue:
                    return true;
                case BinaryArithmeticValue bin:
                    return IsThreadInvariant(bin.Left, depth + 1) && IsThreadInvariant(bin.Right, depth + 1);
                case UnaryArithmeticValue un:
                    return IsThreadInvariant(un.Value, depth + 1);
                case ConvertValue cv:
                    return IsThreadInvariant(cv.Value, depth + 1);
                case GetField gf when gf.ObjectValue.Resolve() is global::ILGPU.IR.Values.Parameter:
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        /// Records the store site of <paramref name="target"/> for output buffer <paramref name="outKey"/> (once per
        /// distinct address expression), in IR order, so the slot numbers the varyings use and the address split the
        /// readback uses are fixed before any code is generated.
        /// </summary>
        private void RecordStoreSite(int outKey, Value target, Store store)
        {
            string key = StoreSiteKey(target);
            var occurrence = (store.BasicBlock, _valuePositions.GetValueOrDefault(store, -1));
            if (_storeSlotByKey.TryGetValue((outKey, key), out int existing))
            {
                _storeSites[outKey][existing].Stores.Add(occurrence);
                return;
            }
            var storedValue = store.Value;
            if (!_storeSites.TryGetValue(outKey, out var sites))
                _storeSites[outKey] = sites = new List<StoreSite>();
            var (signature, constant) = StoreAddressSplit(target);
            var site = new StoreSite
            {
                Key = key, BaseSignature = signature, Const = constant, Slot = sites.Count,
                ValueType = TypeGenerator[storedValue.Type], Invariant = IsAddressThreadInvariant(target),
            };
            int group = sites.FindIndex(s => s.BaseSignature == signature);
            site.Group = group >= 0 ? sites[group].Group : sites.Select(s => s.Group + 1).DefaultIfEmpty(0).Max();
            site.Stores.Add(occurrence);
            sites.Add(site);
            _storeSlotByKey[(outKey, key)] = site.Slot;
            _currentStoreSlot[outKey] = site.Slot + 1;
        }

        private int GetStoreSlot(int paramIndex, global::ILGPU.IR.Values.Store storeVal)
        {
            var target = storeVal.Target.Resolve();
            string key = target is LoadElementAddress lea ? $"{lea.Source}[{lea.Offset}]" : target.ToString();
            if (_storeSlotByKey.TryGetValue((paramIndex, key), out int slot))
                return slot;
            slot = _currentStoreSlot.GetValueOrDefault(paramIndex, 0);
            _currentStoreSlot[paramIndex] = slot + 1;
            _storeSlotByKey[(paramIndex, key)] = slot;
            return slot;
        }
        // Params targeted by GenericAtomic (Atomic.Add etc.) — get atomic vote TF varyings
        private readonly HashSet<int> _atomicParamIndices = new();

        // Input buffer detection: params with Load sources get sampler uniforms
        private readonly HashSet<int> _inputParamIndices = new();

        // Kernel-param packed-4-bit views passed BY VALUE into a [NoInlining] helper (the view is
        // never loaded in the kernel body, only forwarded). The call site expands each into the
        // sampler triple (u_param{N}, u_param{N}_tileW, u_param{N}_offset); see AnalyzeHelperPackedViewParams.
        private readonly HashSet<int> _helperPackedViewKernelParams = new();
        // True when any helper-forwarded packed view is FP4 (forces the _e2m1_to_f32 emulation lib).
        private bool _kernelReferencesFP4ViaHelper = false;

        // Hoisting
        private readonly HashSet<Value> _hoistedPrimitives = new();
        private readonly HashSet<Value> _hoistedIndexFields = new();


        // Parameter binding info for runtime
        private readonly List<KernelParameterBinding> _parameterBindings = new();

        // Output buffer info
        private readonly List<OutputVaryingInfo> _outputVaryings = new();
        // Pre-indexed lookups for O(1) output varying access (built after all varyings are added)
        private Dictionary<int, OutputVaryingInfo>? _atomicVoteIndex;           // paramIdx → atomic vote varying
        private Dictionary<(int, string), OutputVaryingInfo>? _emulatedIndex;   // (paramIdx, suffix) → emulated varying
        private Dictionary<(int, int, string), OutputVaryingInfo>? _emulatedSlotIndex; // (paramIdx, slot, suffix) → multi-store emulated-64-bit varying
        private Dictionary<(int, int), OutputVaryingInfo>? _storeSlotIndex;     // (paramIdx, slot) → multi-store varying
        private Dictionary<int, OutputVaryingInfo>? _singleStoreIndex;          // paramIdx → single-store varying (slot < 0)
        private Dictionary<int, OutputVaryingInfo>? _paramFallbackIndex;        // paramIdx → first varying for param

        // Struct buffer field counts: paramIndex → number of flattened scalar fields
        private readonly Dictionary<int, int> _structFieldCounts = new();
        // Struct buffer field GLSL types + emulated-64-bit shape: paramIndex → [(fieldType0, isEmu64, isF64), ...]
        private readonly Dictionary<int, List<(string GlslType, bool IsEmulated64, bool IsF64)>> _structFieldTypes = new();
        /// <summary>Struct buffers -> their element type, by buffer key: a view parameter's index, or the synthetic index of a view
        /// inside a struct parameter.</summary>
        private readonly Dictionary<int, StructureType> _structElementTypes = new();

        /// <summary>
        /// Registers buffer <paramref name="key"/> as a struct buffer (its texture is the elements' raw bytes, see
        /// <see cref="StructLeafFetchExpr"/>) when its element is a struct with no GLSL vector form.
        /// </summary>
        private bool TryRegisterStructBuffer(int key, TypeNode? elementType)
        {
            if (elementType is not StructureType structType) return false;
            string name = TypeGenerator[structType];
            if (name.StartsWith("vec") || name.StartsWith("ivec") || name.StartsWith("uvec")) return false;
            var flatFields = FlattenStructFields(structType);
            _structFieldCounts[key] = flatFields.Count;
            _structFieldTypes[key] = flatFields;
            _structElementTypes[key] = structType;
            return true;
        }
        // Sub-word element tracking: paramIndex → elementByteSize (1=byte, 2=short/half)
        private readonly Dictionary<int, int> _subWordParams = new();
        // Float16 sub-word params need f16-to-f32 conversion instead of sign extension
        private readonly HashSet<int> _subWordFloat16Params = new();
        private readonly HashSet<int> _subWordBFloat16Params = new();
        // FP8 sub-word params (1-byte storage, 4 per R32I texel): paramIdx -> isE4M3
        // (true = Float8E4M3, false = Float8E5M2). Load/store apply _e4m3/_e5m2 conversion.
        private readonly Dictionary<int, bool> _subWordFloat8Params = new();
        // FP4 sub-word params (E2M1FN, 1-byte storage, 4-bit value in low nibble, 4 per R32I texel).
        // Load/store apply _e2m1_to_f32 / _f32_to_e2m1 conversion (value computes as float).
        private readonly HashSet<int> _subWordFloat4Params = new();
        // Packed 4-bit int params (QInt4/QUInt4): TRUE 2-nibbles-per-byte (8 per R32I texel). LOAD
        // extracts the (idx&7) nibble of texel (idx>>3) and sign-extends. STORE needs atomic word
        // RMW which WebGL has no instruction for (Transform Feedback is gather-only, one record per
        // thread) - so a packed in-kernel store is structurally impossible on WebGL and fails loud.
        private readonly HashSet<int> _subWordQInt4Params = new();
        // Unsigned sub-word params need zero-extension instead of sign extension
        private readonly HashSet<int> _subWordUnsignedParams = new();
        // Maps LEA variable names to their sub-word param index
        private readonly Dictionary<string, int> _subWordLEAVars = new();

        // === Body-struct parameter support (mirror of WGSL _bodyStructParams pattern) ===
        // A body struct is a value-type kernel parameter whose fields include 2+ ArrayView<T>.
        // Each view field becomes its own sampler binding (u_param{N}_f{M}); host-side
        // dispatch decomposes the body struct into per-field buffer_ref entries with a
        // synthetic param index = (paramIndex + 1) * 1000 + fieldIdx.
        // Populated by ScanBodyStructParams in GenerateCode() before the analyzers run.
        private readonly Dictionary<int, List<BodyStructFieldInfoGL>> _bodyStructParamsGL = new();
        // (paramIdx, fieldIdx) -> field-local variable name in the kernel body (for GetField redirect)
        private readonly Dictionary<(int, int), string> _bodyStructFieldVars = new();
        // synthetic param index -> binding name override for ALL body-struct view fields.
        // Used by every site that would emit `u_param{N}` for a single-view param so the
        // body-struct path emits `u_param{realN}_f{M}` instead. Populated by EmitBodyStructDeclarations.
        private readonly Dictionary<int, string> _bodyStructFieldBindingNames = new();
        // Type IDs of body struct C# types — GLSLTypeGenerator skips emitting their UBO
        // struct definitions because the fields don't make sense as UBO scalars.
        private readonly HashSet<long> _bodyStructTypesToSkip = new();

        /// <summary>
        /// During cross-assembly MethodCall inlining, maps helper-method
        /// <see cref="Parameter"/> nodes to the kernel call-site argument values so
        /// <see cref="ResolveToParameter"/> and <see cref="TryFindBodyStructRoot"/> see
        /// the real body-struct kernel param (e.g. TensorView inp), not the helper's
        /// distinct Parameter object.
        /// </summary>
        private readonly Dictionary<global::ILGPU.IR.Values.Parameter, Value> _inlineParamAliasesGL = new();

        /// <summary>
        /// Kernel parameter offset: number of leading IR parameters that are NOT user buffers.
        ///
        /// For auto-grouped stream kernels (LoadAutoGroupedStreamKernel&lt;Index1D, ...&gt;),
        /// Method.Parameters[0] is the implicit thread index — skip it.
        ///
        /// For explicitly-launched kernels (LoadStreamKernel&lt;TParam&gt;) and grid-stride
        /// (LongIndex1D-first) kernels, Method.Parameters[0] is a user param — do NOT skip.
        ///
        /// Mirrors `WGSLKernelFunctionGenerator.KernelParamOffset` so explicit-launch +
        /// body-struct kernels (e.g. Tests23_RegisterHeavyBody_ExplicitOneByOne) bind the
        /// body struct param correctly instead of treating it as the implicit index.
        /// </summary>
        private int KernelParamOffset
        {
            get
            {
                if (EntryPoint.IndexType == IndexType.None) return 0;

                // Auto-grouped kernels: first param is always the thread index — skip it.
                if (EntryPoint.IndexType != IndexType.KernelConfig) return 1;

                // KernelConfig (explicit-launch / grid-stride): inspect the first param type.
                // Index1D/2D/3D → stream-kernel index, skip. LongIndex1D/2D/3D or any user
                // type (struct, ArrayView) → don't skip.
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

        #region Constructor

        public GLSLKernelFunctionGenerator(in GeneratorArgs args, Method method, Allocas allocas)
            : base(args, method, allocas)
        {
            _generatorArgs = args;
            EntryPoint = args.EntryPoint;
            SharedAllocations = args.SharedAllocations;
            DynamicSharedAllocations = args.DynamicSharedAllocations;

            AnalyzeCrossBlockPointers();
            AnalyzeHelperPackedViewParams();
        }

        /// <summary>
        /// Pre-pass (runs in the kernel-gen CONSTRUCTOR, which is sequential and completes BEFORE
        /// the parallel <c>GenerateCode()</c> of all generators in CodeGeneratorBackend) that records,
        /// for every kernel-param packed-4-bit ArrayView (FP4/QInt4/QUInt4) passed BY VALUE into a
        /// [NoInlining] helper, the corresponding (helper Method.Id, helper param Index) -> packed info.
        /// The helper generator (GLSLFunctionGenerator) reads this map to emit a sampler-TRIPLE param
        /// signature + the 8-nibbles/word texelFetch load. Only the kernel-gen can derive QUInt4 vs
        /// QInt4 signedness (it has the CLR <see cref="EntryPoint"/> parameter types); the helper IR
        /// only carries the shared <c>BasicValueType.QInt4</c>. FP4 is unambiguous from the IR.
        /// Must be populated here (not during GenerateCode) because GenerateCode runs in parallel with
        /// the helper-gen, which would otherwise race on the shared dictionary.
        /// </summary>
        private void AnalyzeHelperPackedViewParams()
        {
            int paramOffset = KernelParamOffset;
            foreach (var block in Method.Blocks)
            {
                foreach (var value in block)
                {
                    if (value.Value is not MethodCall call) continue;
                    var callee = call.Target;
                    if (callee is null || !callee.HasImplementation) continue;

                    for (int i = 0; i < call.Count && i < callee.Parameters.Count; i++)
                    {
                        var arg = call[i].Resolve();
                        if (ResolveToParameterStatic(arg) is not global::ILGPU.IR.Values.Parameter kp)
                            continue;
                        if (kp.Index < paramOffset) continue;
                        if (kp.ParameterType is not ViewType vt) continue;
                        if (vt.ElementType is not PrimitiveType pet) continue;

                        bool isFloat4 = pet.BasicValueType == BasicValueType.Float4E2M1;
                        bool isQInt4 = pet.BasicValueType == BasicValueType.QInt4;
                        if (!isFloat4 && !isQInt4) continue;

                        // QInt4/QUInt4 share BasicValueType.QInt4 - recover unsignedness from the CLR
                        // kernel parameter type (QUInt4 element => zero-extend the nibble 0..15).
                        bool isUnsigned = false;
                        if (isQInt4)
                        {
                            int userIdx = kp.Index - paramOffset;
                            if (userIdx >= 0 && userIdx < EntryPoint.Parameters.Count)
                            {
                                var clrType = EntryPoint.Parameters[userIdx];
                                if (clrType.IsGenericType)
                                {
                                    var genArgs = clrType.GetGenericArguments();
                                    if (genArgs.Length > 0 && genArgs[0] == typeof(QUInt4))
                                        isUnsigned = true;
                                }
                            }
                        }

                        var helperParam = callee.Parameters[i];
                        _generatorArgs.HelperPackedViewParams[(callee.Id, helperParam.Index)] =
                            new PackedViewParamInfo(isFloat4, isUnsigned);

                        // The kernel must expose this view as an INPUT sampler (u_param{N} +
                        // _tileW/_offset) so the call site can pass the triple into the helper - even
                        // though the kernel body never LOADs it itself (AnalyzeInputBuffers only finds
                        // in-kernel Loads). Also force the matching emulation library (FP4 needs
                        // _e2m1_to_f32) since KernelUsesEmulatedTypes' IR scan won't see the type - it
                        // only lives in the helper body.
                        _inputParamIndices.Add(kp.Index);
                        _helperPackedViewKernelParams.Add(kp.Index);
                        if (isFloat4) _kernelReferencesFP4ViaHelper = true;
                    }
                }
            }
        }

        /// <summary>Stored args for accessing shared OutputVaryings collection.</summary>
        private readonly GeneratorArgs _generatorArgs;

        #endregion

        #region Analysis

        private void AnalyzeCrossBlockPointers()
        {
            // Find LEA values used in different blocks
            var leaBlocks = new Dictionary<Value, BasicBlock>();
            foreach (var block in Method.Blocks)
            {
                foreach (var value in block)
                {
                    if (value.Value is LoadElementAddress lea)
                        leaBlocks[lea] = block;
                }
            }

            foreach (var block in Method.Blocks)
            {
                foreach (var value in block)
                {
                    if (value.Value is global::ILGPU.IR.Values.Load load)
                    {
                        var src = load.Source.Resolve();
                        if (src is LoadElementAddress lea && leaBlocks.TryGetValue(lea, out var defBlock) && defBlock != block)
                            _crossBlockPointers.Add(lea);
                    }
                    else if (value.Value is Store store)
                    {
                        var tgt = store.Target.Resolve();
                        if (tgt is LoadElementAddress lea && leaBlocks.TryGetValue(lea, out var defBlock) && defBlock != block)
                            _crossBlockPointers.Add(lea);
                    }
                }
            }
        }

        /// <summary>
        /// Pre-scan all IR blocks to detect which buffer parameters are targets of
        /// Store instructions. Only those params need TF output varyings. This avoids
        /// wasting TF slots on read-only input buffers, which causes interleaving
        /// bugs in multi-buffer kernels.
        /// </summary>
        /// <summary>
        /// Resolves a buffer access (load source or store target) to the param index used
        /// for input/output/TF tracking. Body-struct view fields use the synthetic index
        /// from <see cref="TryResolveBodyStructField"/> (handles ArrayView1D wrapper chains);
        /// direct view params use their kernel param index.
        /// </summary>
        private bool TryGetBufferTrackingKey(Value src, int paramOffset, out int bufferKey)
        {
            bufferKey = -1;
            var resolved = src.Resolve();
            if (TryResolveBodyStructField(resolved, out _, out _, out var bsInfo) && bsInfo.IsView)
            {
                bufferKey = bsInfo.SyntheticParamIndex;
                return true;
            }
            var (param, fieldIdx) = ResolveToParamAndFieldStatic(resolved);
            if (param == null || param.Index < paramOffset)
                return false;
            bufferKey = (fieldIdx >= 0 && _bodyStructParamsGL.TryGetValue(param.Index, out var bsf)
                && fieldIdx < bsf.Count && bsf[fieldIdx].IsView)
                ? bsf[fieldIdx].SyntheticParamIndex
                : param.Index;
            return true;
        }

        private void AnalyzeOutputBuffers()
        {
            int paramOffset = KernelParamOffset;
            // Track unique LEA source expressions (array[index]) per param.
            // Multiple LEA IR nodes for the same buffer[index] in different code paths
            // should count as 1 store. Only LEAs with distinct indices (e.g., data[i*6+0]
            // vs data[i*6+1]) represent true multi-store patterns.
            var uniqueLeaExprs = new Dictionary<int, HashSet<string>>();
            foreach (var block in Method.Blocks)
            {
                int position = 0;
                foreach (var entry in block)
                    _valuePositions[entry.Value] = position++;
            }
            foreach (var block in Method.Blocks)
            {
                foreach (var value in block)
                {
                    if (value.Value is Store store)
                    {
                        var target = store.Target.Resolve();
                        if (TryGetBufferTrackingKey(target, paramOffset, out int outKey))
                        {
                            _outputParamIndices.Add(outKey);
                            RecordStoreSite(outKey, target, store);
                            if (!uniqueLeaExprs.TryGetValue(outKey, out var exprSet))
                            {
                                exprSet = new HashSet<string>();
                                uniqueLeaExprs[outKey] = exprSet;
                            }
                            // Use the LEA's source expression (array+index) as key.
                            // LEA nodes like lea._1433: output_1408[index_1406] and
                            // lea._1442: output_1408[index_1406] share the same source expression
                            // and should count as 1.
                            if (target is LoadElementAddress lea)
                            {
                                // Extract the source expression (Source[index]) for deduplication
                                string sourceExpr = $"{lea.Source}[{lea.Offset}]";
                                exprSet.Add(sourceExpr);
                            }
                            else
                            {
                                // Non-LEA targets are unique per store
                                exprSet.Add(target.ToString());
                            }
                        }
                    }
                    else if (value.Value is GenericAtomic atomic)
                    {
                        // Atomic operations (Atomic.Add etc.) write to a buffer element.
                        // Mark the target param as an output so it gets an atomic vote TF varying.
                        var atomicTarget = atomic.Target.Resolve();
                        if (TryGetBufferTrackingKey(atomicTarget, paramOffset, out int outKey))
                        {
                            _atomicParamIndices.Add(outKey);
                            _outputParamIndices.Add(outKey);
                        }
                    }
                }
            }
            // Populate store counts from unique source expression counts
            foreach (var kvp in uniqueLeaExprs)
                _outputStoreCount[kvp.Key] = kvp.Value.Count;
        }

        /// <summary>
        /// Pre-scan all IR blocks to detect which buffer parameters are sources of
        /// Load instructions. Only those params need sampler uniform declarations.
        /// Output-only buffers (in _outputParamIndices but NOT in _inputParamIndices)
        /// must NOT have sampler uniforms, because WebGL 2 generates GL_INVALID_OPERATION
        /// when an active sampler has no valid texture bound.
        /// </summary>
        private void AnalyzeInputBuffers()
        {
            int paramOffset = KernelParamOffset;
            foreach (var block in Method.Blocks)
            {
                foreach (var value in block)
                {
                    if (value.Value is global::ILGPU.IR.Values.Load load)
                    {
                        // Trace: Load.Source → LEA → GetField? → ... → Parameter.
                        // Body-struct view-field loads key by synthetic param index.
                        if (TryGetBufferTrackingKey(load.Source.Resolve(), paramOffset, out int inKey))
                            _inputParamIndices.Add(inKey);
                    }
                }
            }
        }

        /// <summary>
        /// Walks chained GetFields starting from <paramref name="src"/> looking for
        /// a body-struct view field. Handles two shapes:
        /// 1. Raw ArrayView field: `GetField(bodyStructParam, fi)` (one step)
        /// 2. ArrayView1D-wrapped field: `GetField(GetField(bodyStructParam, fi), 0)`
        ///    (two steps — outer extracts the wrapper, inner extracts BaseView)
        /// Returns true with the body-struct param index, view-field index in the
        /// outer body struct, and the field info when matched.
        /// </summary>
        private bool TryResolveBodyStructField(Value src,
            out int bodyParamIdx, out int bodyFieldIdx, out BodyStructFieldInfoGL info)
        {
            bodyParamIdx = -1; bodyFieldIdx = -1; info = null!;

            if (src is GetField gf && TryFindBodyStructRoot(gf, out var bsParam, out var rootInfo, out _))
            {
                if (rootInfo.IsView)
                {
                    bodyParamIdx = bsParam.Index;
                    bodyFieldIdx = rootInfo.FieldIndex;
                    info = rootInfo;
                    return true;
                }
            }
            return false;
        }

        /// <summary>
        /// Walks a GetField chain back to its root parameter. If the chain terminates
        /// at a body-struct parameter, returns the body-struct field info for the
        /// outermost GetField (i.e. the one extracting the user's C# field directly
        /// from the body struct). chainDepth is the count of GetField links walked
        /// (1 = direct, 2 = ArrayView1D wrapper, 3+ = deeper unwrap of BaseView etc).
        /// </summary>
        /// <summary>
        /// Cross-assembly MethodCall inlining binds callee <c>this</c> to a
        /// <see cref="Load"/> of a struct snapshot, not always the kernel
        /// <see cref="global::ILGPU.IR.Values.Parameter"/> directly. Peel those wrappers
        /// before body-struct root detection.
        /// </summary>
        private static Value? PeelStructAccessRoot(Value root)
        {
            var current = root.Resolve();
            for (int i = 0; i < 16 && current != null; i++)
            {
                if (current is global::ILGPU.IR.Values.Load load)
                    current = load.Source.Resolve();
                else if (current is ConvertValue cv)
                    current = cv.Value.Resolve();
                else if (current is AddressSpaceCast asc)
                    current = asc.Value.Resolve();
                else
                    return current;
            }

            return current;
        }

        private bool TryFindBodyStructRoot(GetField value,
            out global::ILGPU.IR.Values.Parameter bodyParam,
            out BodyStructFieldInfoGL rootFieldInfo,
            out int chainDepth)
        {
            bodyParam = null!;
            rootFieldInfo = null!;
            chainDepth = 0;

            // Walk up: collect each GetField link, tracking the outermost (closest to
            // the parameter) field index. The chain looks like:
            //   value = GetField(x_n, fi_n) [innermost to value]
            //   x_n = GetField(x_{n-1}, fi_{n-1})
            //   ...
            //   x_1 = GetField(parameter, outerFi)  // outerFi is the body-struct field index
            //   x_1.ObjectValue.Resolve() is Parameter (or Load(Parameter) after cross-asm inline)
            GetField current = value;
            int outerFi = -1;
            int depth = 0;
            while (true)
            {
                depth++;
                outerFi = current.FieldSpan.Index;
                var resolvedObject = PeelStructAccessRoot(current.ObjectValue);
                if (resolvedObject is global::ILGPU.IR.Values.Parameter param)
                {
                    if (_inlineParamAliasesGL.TryGetValue(param, out var aliasedArg))
                    {
                        var peeledAlias = PeelStructAccessRoot(aliasedArg);
                        if (peeledAlias is global::ILGPU.IR.Values.Parameter kernelParam)
                            param = kernelParam;
                    }

                    if (_bodyStructParamsGL.TryGetValue(param.Index, out var bsFields))
                    {
                        if (outerFi >= 0 && outerFi < bsFields.Count)
                        {
                            bodyParam = param;
                            rootFieldInfo = bsFields[outerFi];
                            chainDepth = depth;
                            return true;
                        }
                    }
                    return false;
                }
                if (resolvedObject is GetField nextGf)
                {
                    current = nextGf;
                    if (depth > 8) return false; // safety cap
                    continue;
                }
                return false;
            }
        }

        /// <summary>
        /// Returns the GLSL uniform/sampler binding name for a given parameter index.
        /// For direct view params returns "u_param{idx}". For synthetic body-struct
        /// view fields (idx >= 1000), returns the per-field name "u_param{realN}_f{fi}"
        /// from _bodyStructFieldBindingNames. Use this everywhere a texelFetch or
        /// uniform reference is emitted — concatenating "_offset", "_tileW", "_length"
        /// onto the result yields the matching companion uniforms.
        /// </summary>
        private string GetParamBindingName(int paramIdx)
        {
            if (paramIdx >= 1000 && _bodyStructFieldBindingNames.TryGetValue(paramIdx, out var name))
                return name;
            return $"u_param{paramIdx}";
        }

        /// <summary>
        /// Walks a value tree and returns (parameter, getFieldIndex) where getFieldIndex
        /// is the field index of the FIRST GetField encountered while walking up to a
        /// Parameter. Returns -1 when the value resolves directly to a Parameter without
        /// any GetField in the chain (i.e. direct view-param access, not a body-struct
        /// field access).
        ///
        /// Used by AnalyzeInputBuffers / AnalyzeOutputBuffers to track per-field
        /// input/output flags via synthetic param index (paramIdx+1)*1000 + fieldIdx
        /// for body-struct view fields.
        /// </summary>
        private static (global::ILGPU.IR.Values.Parameter? Param, int FieldIndex) ResolveToParamAndFieldStatic(Value value)
        {
            return ResolveToParamAndFieldStaticInner(value, -1);
        }

        private static (global::ILGPU.IR.Values.Parameter? Param, int FieldIndex) ResolveToParamAndFieldStaticInner(Value value, int pendingFieldIdx, HashSet<Value>? visitedPhis = null)
        {
            if (value is global::ILGPU.IR.Values.Parameter p) return (p, pendingFieldIdx);
            if (value is GetField gf)
            {
                // First GetField encountered captures the field index. Walking through
                // a body-struct view field is exactly one GetField step above the LEA.
                int captured = pendingFieldIdx >= 0 ? pendingFieldIdx : gf.FieldSpan.Index;
                return ResolveToParamAndFieldStaticInner(gf.ObjectValue, captured, visitedPhis);
            }
            if (value is global::ILGPU.IR.Values.Load load) return ResolveToParamAndFieldStaticInner(load.Source, pendingFieldIdx, visitedPhis);
            if (value is LoadElementAddress lea) return ResolveToParamAndFieldStaticInner(lea.Source, pendingFieldIdx, visitedPhis);
            if (value is LoadFieldAddress lfa) return ResolveToParamAndFieldStaticInner(lfa.Source, pendingFieldIdx, visitedPhis);
            if (value is NewView nv) return ResolveToParamAndFieldStaticInner(nv.Pointer, pendingFieldIdx, visitedPhis);
            if (value is AddressSpaceCast asc) return ResolveToParamAndFieldStaticInner(asc.Value, pendingFieldIdx, visitedPhis);
            if (value is SubViewValue sv) return ResolveToParamAndFieldStaticInner(sv.Source, pendingFieldIdx, visitedPhis);
            // AsAligned/AlignTo are compile-time alignment hints — the runtime view is the source,
            // so trace through to the underlying view/param (else a `view.AsAligned16()[i]` load never
            // resolves to its param → the param isn't classified as an input buffer / no sampler).
            if (value is global::ILGPU.IR.Values.BaseAlignOperationValue align) return ResolveToParamAndFieldStaticInner(align.Source, pendingFieldIdx, visitedPhis);
            if (value is ConvertValue cv) return ResolveToParamAndFieldStaticInner(cv.Value, pendingFieldIdx, visitedPhis);
            if (value is PhiValue phi)
            {
                // a loop-carried view phi reaches itself (directly or through other phis): visit each phi once
                visitedPhis ??= new HashSet<Value>();
                if (!visitedPhis.Add(phi)) return (null, -1);
                for (int i = 0; i < phi.Count; i++)
                {
                    var (paramX, fldX) = ResolveToParamAndFieldStaticInner(phi[i], pendingFieldIdx, visitedPhis);
                    if (paramX != null) return (paramX, fldX);
                }
            }
            return (null, -1);
        }

        /// <summary>
        /// Static version of ResolveToParameter that doesn't depend on code gen state.
        /// Used during pre-scan analysis before code generation starts.
        /// </summary>
        private static global::ILGPU.IR.Values.Parameter? ResolveToParameterStatic(Value value, HashSet<Value>? visitedPhis = null)
        {
            if (value is global::ILGPU.IR.Values.Parameter p) return p;
            if (value is GetField gf) return ResolveToParameterStatic(gf.ObjectValue, visitedPhis);
            if (value is global::ILGPU.IR.Values.Load load) return ResolveToParameterStatic(load.Source, visitedPhis);
            if (value is LoadElementAddress lea) return ResolveToParameterStatic(lea.Source, visitedPhis);
            if (value is LoadFieldAddress lfa) return ResolveToParameterStatic(lfa.Source, visitedPhis);
            // NewView creates a view from a pointer — trace through to the source
            if (value is NewView nv) return ResolveToParameterStatic(nv.Pointer, visitedPhis);
            // AddressSpaceCast changes address space — trace through
            if (value is AddressSpaceCast asc) return ResolveToParameterStatic(asc.Value, visitedPhis);
            // SubViewValue creates a sub-range — trace the source view
            if (value is SubViewValue sv) return ResolveToParameterStatic(sv.Source, visitedPhis);
            // AsAligned/AlignTo are compile-time alignment hints — trace through to the source view
            if (value is global::ILGPU.IR.Values.BaseAlignOperationValue align) return ResolveToParameterStatic(align.Source, visitedPhis);
            // ConvertValue (pointer/view casts) — trace through
            if (value is ConvertValue cv) return ResolveToParameterStatic(cv.Value, visitedPhis);
            if (value is PhiValue phi)
            {
                // a loop-carried view phi reaches itself (directly or through other phis): visit each phi once
                visitedPhis ??= new HashSet<Value>();
                if (!visitedPhis.Add(phi)) return null;
                // For phi nodes, check all source values — if any traces to a buffer param, include it
                for (int i = 0; i < phi.Count; i++)
                {
                    var result = ResolveToParameterStatic(phi[i], visitedPhis);
                    if (result != null) return result;
                }
            }
            return null;
        }

        #endregion

        #region Code Generation

        public override void GenerateHeader(StringBuilder builder)
        {
            // Precision and version are added in WebGLBackend.CreateKernelBuilder
        }

        public override void GenerateCode()
        {
            // -1. A VIEW chosen at run time (a select or phi of views: `c ? x.SubView(..) : x.SubView(..)`) has no GLSL
            //     form here - a sub-view only exists inside the element-address chain that indexes it - and generated
            //     GLSL that read undeclared variables ("'v_N' : undeclared identifier") or lost the store. Refuse it.
            foreach (var block in Method.Blocks)
            {
                foreach (var entry in block)
                {
                    var value = entry.Value;
                    if (value.Type is global::ILGPU.IR.Types.ViewType
                        && (value is global::ILGPU.IR.Values.Predicate || value is global::ILGPU.IR.Values.PhiValue))
                        throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                            feature: $"a view chosen at run time (a select or phi of views) in kernel '{Method.Name}'",
                            backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                            remediation: "Index each view in its own branch, or pass the offset as an int and index one view " +
                                "with it. WebGPU, CUDA, OpenCL, Wasm and the CPU backends run it.");
                }
            }

            // -0.5. Shared memory: dynamic is refused, static recorded as a group feature (NoteSharedAllocation), before
            //       anything is generated (an allocation the body never reaches counts too; the kernel declares it).
            foreach (var shared in SharedAllocations.Allocas)
                NoteSharedAllocation(shared.Alloca);
            foreach (var shared in DynamicSharedAllocations.Allocas)
                NoteSharedAllocation(shared.Alloca);

            // 0. Scan kernel parameters for body structs (struct params with multiple
            //    ArrayView fields). Must run BEFORE the analyzers so AnalyzeOutputBuffers
            //    and AnalyzeInputBuffers can route through GetField for body-struct view
            //    fields via the synthetic param-index encoding.
            ScanBodyStructParams();

            // 1. Detect emulated 64-bit parameters
            DetectEmulatedParameters();

            // 1.5. Detect which buffer params are store targets (need TF outputs)
            AnalyzeOutputBuffers();

            // 1.6. Detect which buffer params are load sources (need sampler uniforms)
            AnalyzeInputBuffers();

            // 1.7. Outputs stored only at the thread's own element: they read their element back for the initial value
            foreach (var key in _storeSites.Keys)
                if (IsOwnElementCandidate(key)) _inputParamIndices.Add(key);

            // 2. Analyze hoisting needs
            AnalyzeHoisting();

            // 3. Post-dominators and loops already created in constructor

            // 4. Emit emulation library only if the kernel actually uses f64/i64/f16 types.
            //    Including the library unconditionally produces a massive vertex shader
            //    that ANGLE's D3D11 backend cannot compile with Transform Feedback.
            var (kernelNeedsF64, kernelNeedsI64, kernelNeedsF16, kernelNeedsBF16, kernelNeedsFP8, kernelNeedsFP4) = KernelUsesEmulatedTypes();
            // A packed FP4 view forwarded to a [NoInlining] helper has no Float4E2M1 IR value in the
            // KERNEL body (the kernel just passes the view through), so the IR scan above misses it.
            // The helper body calls _e2m1_to_f32, which must be emitted in the (shared) kernel-level
            // emulation library or the helper fails to link. AnalyzeHelperPackedViewParams set the flag.
            kernelNeedsFP4 = kernelNeedsFP4 || _kernelReferencesFP4ViaHelper;
            // Float16 emulation is always active on WebGL when the kernel uses Half
            // types - GLSL ES 3.0 has no hardware f16 path. Detected via IR scan above,
            // not just _subWordFloat16Params (which is populated AFTER library emission).
            if ((Backend.EnableF64Emulation && kernelNeedsF64) ||
                (Backend.EnableI64Emulation && kernelNeedsI64) ||
                kernelNeedsF16 || kernelNeedsBF16 || kernelNeedsFP8 || kernelNeedsFP4)
            {
                Builder.AppendLine("// ============ Emulation Library ============");
                Builder.AppendLine(GLSLEmulationLibrary.GetEmulationLibrary(
                    Backend.EnableF64Emulation && kernelNeedsF64,
                    Backend.F64Mode,
                    Backend.EnableI64Emulation && kernelNeedsI64,
                    kernelNeedsF16,
                    includeBF16: kernelNeedsBF16,
                    includeFP8: kernelNeedsFP8,
                    includeFP4: kernelNeedsFP4));
            }

            // Correctly rounded f32 division / sqrt (the emitters call them unless MathMode.Fast)
            // A placeholder WebGLBackend replaces with the functions only when the finished shader calls one (else every
            // shader carried ~100 dead lines; Geordi measured the WGSL twin at +4,034 chars per VP9 shader, 2026-11-14).
            Builder.AppendLine(GLSLEmulationLibrary.F32CorrectlyRoundedPlaceholder);

            // 5. Insert a placeholder for struct type definitions.
            //    Struct types are discovered lazily during EmitParameterDeclarations() and
            //    later code generation, so we can't emit them here yet. The placeholder
            //    will be replaced with actual struct definitions in WebGLBackend.CreateKernel()
            //    after all code generation is complete.
            Builder.AppendLine("// __STRUCT_DEFS_PLACEHOLDER__");

            // 6. Emit parameter declarations (uniforms and samplers)
            EmitParameterDeclarations();

            // 7. Emit output varyings for Transform Feedback
            EmitOutputVaryings();
            BuildOutputVaryingIndex();

            // 8. Emit main() vertex shader entry point
            Builder.AppendLine("void main() {");
            PushIndent();

            // 9. Setup index from gl_VertexID
            SetupIndexVariables();

            // 10. Load parameters into local variables
            SetupParameterBindings();

            // 10.5. Initialize atomic vote varyings to 0 before the kernel body may return early.
            // This ensures threads that take an early-return path emit 0 (no contribution).
            InitializeAtomicVoteVaryings();

            // 11. Emit hoisted variable declarations
            EmitHoistedDeclarations();

            // 12. Generate kernel body
            GenerateKernelBody();

            PopIndent();
            Builder.AppendLine("}");
        }

        #endregion

        #region Emulated Parameter Detection

        private void DetectEmulatedParameters()
        {
            int paramOffset = KernelParamOffset;
            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                var type = param.ParameterType;
                var unwrapped = UnwrapType(type);

                if (unwrapped is PrimitiveType pt)
                {
                    if (Backend.EnableF64Emulation && pt.BasicValueType == BasicValueType.Float64)
                        _emulatedF64Params.Add(param.Index);
                    else if (Backend.EnableI64Emulation && pt.BasicValueType == BasicValueType.Int64)
                        _emulatedI64Params.Add(param.Index);
                }
            }
        }

        /// <summary>
        /// Scans the kernel's parameters and IR values to determine if f64/i64
        /// emulation types are actually used. This prevents unconditionally including
        /// the entire emulation library for simple float32 kernels, which causes
        /// ANGLE D3D11 to fail compiling the large vertex shader.
        /// </summary>
        private (bool needsF64, bool needsI64, bool needsF16, bool needsBF16, bool needsFP8, bool needsFP4) KernelUsesEmulatedTypes()
        {
            bool needsF64 = _emulatedF64Params.Count > 0;
            bool needsI64 = _emulatedI64Params.Count > 0;
            bool needsF16 = _subWordFloat16Params.Count > 0;
            bool needsBF16 = _subWordBFloat16Params.Count > 0;
            bool needsFP8 = _subWordFloat8Params.Count > 0;
            bool needsFP4 = _subWordFloat4Params.Count > 0;

            // Early exit if all already detected from parameters
            if (needsF64 && needsI64 && needsF16 && needsBF16 && needsFP8 && needsFP4) return (needsF64, needsI64, needsF16, needsBF16, needsFP8, needsFP4);

            // Scan all values in the kernel's IR blocks for f64/i64/f16 usage
            foreach (var block in Method.Blocks)
            {
                foreach (Value value in block)
                {
                    var bvt = value.BasicValueType;
                    if (!needsF64 && bvt == BasicValueType.Float64)
                        needsF64 = true;
                    if (!needsI64 && bvt == BasicValueType.Int64)
                        needsI64 = true;
                    if (!needsF16 && bvt == BasicValueType.Float16)
                        needsF16 = true;
                    if (!needsBF16 && bvt == BasicValueType.BFloat16)
                        needsBF16 = true;
                    if (!needsFP8 && (bvt == BasicValueType.Float8E4M3 || bvt == BasicValueType.Float8E5M2))
                        needsFP8 = true;
                    if (!needsFP4 && bvt == BasicValueType.Float4E2M1)
                        needsFP4 = true;

                    if (needsF64 && needsI64 && needsF16 && needsBF16 && needsFP8 && needsFP4) return (needsF64, needsI64, needsF16, needsBF16, needsFP8, needsFP4);
                }
            }

            return (needsF64, needsI64, needsF16, needsBF16, needsFP8, needsFP4);
        }

        private static TypeNode UnwrapType(TypeNode type)
        {
            while (type is PointerType pt) type = pt.ElementType;
            while (type is ViewType vt) type = vt.ElementType;
            // For ArrayView2D/3D: the IR type is a StructureType wrapping a ViewType + stride info.
            // Use structural detection (matching IsMultiDim approach) instead of string check,
            // because StructureType.ToString() doesn't contain "ArrayView".
            if (type is StructureType st && st.NumFields > 0 &&
                (st.Fields[0] is ViewType || st.Fields[0] is PointerType || st.Fields[0].ToString().Contains("View")))
            {
                // The first flattened field is the buffer pointer — unwrap it to get element type
                return UnwrapType(st.Fields[0]);
            }
            return type;
        }

        #endregion

        #region Hoisting Analysis

        private void AnalyzeHoisting()
        {
            // For single-block kernels, no hoisting is needed.
            if (Method.Blocks.Count <= 1) return;

            // For multi-block kernels (state machine path), GLSL switch/case blocks
            // have strict scoping — variables declared inside one case {} block are not
            // visible in other case blocks. Hoist ALL values to function scope to avoid
            // undeclared identifier errors.
            foreach (var block in Method.Blocks)
            {
                foreach (var value in block)
                {
                    var node = value.Value.Type;
                    // PointerType (LEA results, alloca pointers) must be hoisted: structured
                    // if/else emits branch-scoped `int v_N = ...` otherwise, and a sibling
                    // branch's `v_N = ...` hits undeclared identifier (IntMathTest v_34).
                    if (node.IsPrimitiveType || node.IsStructureType || node is PointerType)
                        _hoistedPrimitives.Add(value.Value);
                }
            }
        }

        #endregion

        #region Body Struct Detection

        /// <summary>
        /// Per-field metadata for a body-struct kernel parameter. Mirrors WGSL's
        /// BodyStructFieldInfo. Populated by ScanBodyStructParams.
        /// </summary>
        private sealed class BodyStructFieldInfoGL
        {
            /// <summary>The IR field index within the parent body-struct type.</summary>
            public int FieldIndex { get; set; }
            /// <summary>The IR type of this field.</summary>
            public TypeNode FieldType { get; set; } = null!;
            /// <summary>True when the field is an ArrayView (raw or wrapped). Maps to a sampler binding.</summary>
            public bool IsView { get; set; }
            /// <summary>True when the field is a primitive scalar. Packed into the existing scalar uniform path.</summary>
            public bool IsScalar { get; set; }
            /// <summary>True when the field is ArrayView1D wrapper metadata (Length / Dense flag) following a view.
            /// Suppressed in code emission; the per-field length uniform is the canonical source.</summary>
            public bool IsViewMetadata { get; set; }
            /// <summary>The C# field index within the user struct (in declaration order). Different from
            /// FieldIndex when the IR flattens ArrayView1D wrappers into multiple IR fields.</summary>
            public int ClrFieldIndex { get; set; }
            /// <summary>The synthetic param index = (paramIndex + 1) * 1000 + FieldIndex.</summary>
            public int SyntheticParamIndex { get; set; }
            /// <summary>The GLSL sampler uniform name (e.g. "u_param2_f0") when IsView.</summary>
            public string BindingName { get; set; } = "";
            /// <summary>Element type GLSL name (int / uint / float) for view fields.</summary>
            public string GlslElementType { get; set; } = "int";
            /// <summary>1 for byte/sbyte, 2 for short/ushort/Half. 0 for full-word fields.</summary>
            public int SubWordElemSize { get; set; }
            /// <summary>True when sub-word and signed (sbyte/short).</summary>
            public bool IsUnsignedSubWord { get; set; }
            /// <summary>True when sub-word and Float16-emulated.</summary>
            public bool IsFloat16 { get; set; }
            /// <summary>True when sub-word and bfloat16-emulated.</summary>
            public bool IsBFloat16 { get; set; }
            /// <summary>True when sub-word and FP8-emulated (1-byte Float8E4M3/E5M2).</summary>
            public bool IsFloat8 { get; set; }
            /// <summary>When <see cref="IsFloat8"/>: true = Float8E4M3, false = Float8E5M2.</summary>
            public bool IsFloat8E4M3 { get; set; }
            /// <summary>True when sub-word and FP4-emulated (E2M1FN, 1-byte storage, 4-bit low nibble).</summary>
            public bool IsFloat4 { get; set; }
            /// <summary>True when a packed 4-bit int (QInt4 / QUInt4, 8 nibbles per texel); the sign is <see cref="IsUnsignedSubWord"/>.</summary>
            public bool IsQInt4 { get; set; }
            /// <summary>The raw element type (PrimitiveType or StructureType) of the view.</summary>
            public TypeNode? ViewElementType { get; set; }
            /// <summary>The C# field type from the user's struct (used by host-side reflection).</summary>
            public Type? ClrFieldType { get; set; }
            /// <summary>The C# field name from the user's struct (debug clarity).</summary>
            public string ClrFieldName { get; set; } = "";
        }

        /// <summary>
        /// True when a TypeNode represents an ArrayView (raw ViewType or a struct whose
        /// first field is a view — i.e. ArrayView1D wrapper).
        /// Mirror of WGSLKernelFunctionGenerator.IsViewFieldType.
        /// </summary>
        private static bool IsViewFieldType(TypeNode type)
        {
            if (type is ViewType) return true;
            if (type is StructureType st)
            {
                if (st.NumFields > 0 &&
                    (st.Fields[0] is ViewType ||
                     st.Fields[0] is PointerType ||
                     st.Fields[0].ToString().Contains("View")))
                    return true;
            }
            if (type.ToString().Contains("View")) return true;
            return false;
        }

        /// <summary>
        /// True for TensorView-shaped body structs: one embedded view (typically
        /// ArrayView1D) plus multiple Int32 shape fields (D0..D3, Rank). These have
        /// NumFields == 6 like ArrayView3D wrappers but are user body structs, not views.
        /// </summary>
        private static bool IsTensorViewLikeBodyStruct(StructureType st)
        {
            int viewFieldCount = 0;
            int int32FieldCount = 0;
            for (int i = 0; i < st.NumFields; i++)
            {
                if (IsViewFieldType(st.Fields[i]))
                    viewFieldCount++;
                else if (st.Fields[i] is PrimitiveType pt
                    && pt.BasicValueType == BasicValueType.Int32)
                    int32FieldCount++;
            }

            return viewFieldCount == 1 && int32FieldCount >= 4;
        }

        /// <summary>
        /// True when a StructureType is a "body struct" — a user-defined struct kernel
        /// parameter holding at least one ArrayView field, distinct from the
        /// ArrayView1D/2D/3D wrappers themselves. Discrimination:
        ///   - 0 view fields → not a body struct (could be a scalar struct UBO, etc.)
        ///   - 2+ view fields → definitely a body struct
        ///   - exactly 1 view field → body struct UNLESS the type matches an
        ///     ArrayView wrapper shape (NumFields ∈ {3,4,6} with Field[0] = View)
        ///
        /// Mirror of WGSL's IsBodyStruct check, generalized to also recognize
        /// single-view body structs like `Tests23_OnlyShortStruct { ArrayView&lt;short&gt; S0 }`.
        /// </summary>
        /// <summary>True when <paramref name="st"/> has at least one view field.</summary>
        private static bool HasViewField(StructureType st)
        {
            for (int i = 0; i < st.NumFields; i++)
                if (IsViewFieldType(st.Fields[i])) return true;
            return false;
        }

        private static bool IsBodyStruct(StructureType st)
        {
            if (IsTensorViewLikeBodyStruct(st))
                return true;

            int viewFieldCount = 0;
            for (int i = 0; i < st.NumFields; i++)
            {
                if (IsViewFieldType(st.Fields[i]))
                    viewFieldCount++;
            }
            if (viewFieldCount == 0) return false;
            if (viewFieldCount >= 2) return true;

            // Exactly 1 view field. Distinguish a body struct (e.g. NumFields=1 with
            // a single ArrayView<T> field) from an ArrayView1D/2D/3D wrapper (NumFields
            // ∈ {3,4,6} with Field[0] being the view pointer).
            if (st.NumFields > 0 && IsViewFieldType(st.Fields[0]))
            {
                if (st.NumFields == 3) return false; // ArrayView1D wrapper
                if (st.NumFields == 4) return false; // ArrayView2D wrapper
                if (st.NumFields == 6) return false; // ArrayView3D wrapper
            }
            return true;
        }

        /// <summary>
        /// Walks kernel parameters and populates _bodyStructParamsGL for each body-struct
        /// parameter. Must run BEFORE AnalyzeOutputBuffers/AnalyzeInputBuffers so those
        /// passes can route through GetField for body-struct view fields.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private void ScanBodyStructParams()
        {
            foreach (var param in Method.Parameters)
            {
                if (param.Index < KernelParamOffset) continue;
                if (param.ParameterType is not StructureType st) continue;
                // A user struct holding a view is a body struct whatever its field count (KernelParameterKinds).
                if (!IsBodyStruct(st) && !(HasViewField(st) && SpawnDev.ILGPU.CodeGen.KernelParameterKinds.IsUserStruct(EntryPoint, param.Index)))
                    continue;

                var fields = new List<BodyStructFieldInfoGL>(st.NumFields);
                int userIdx = param.Index - KernelParamOffset;
                Type? clrParamType = null;
                // the struct's leaves in IR order (a nested struct is replaced by its own fields), which is what
                // clrFieldCounter below counts - the dispatcher reads them through the same list
                List<SpawnDev.ILGPU.CodeGen.ClrStructLeaf>? clrFields = null;
                if (userIdx >= 0 && userIdx < EntryPoint.Parameters.Count)
                {
                    clrParamType = EntryPoint.Parameters[userIdx];
                    if (clrParamType.IsValueType)
                        clrFields = SpawnDev.ILGPU.CodeGen.KernelParameterKinds.FlattenUserStruct(clrParamType);
                }

                // State machine for ArrayView1D-wrapper expanded fields. The IR
                // flattens `ArrayView1D<T, Stride1D.Dense> S` to multiple sequential
                // fields: ViewType, Int64 (Length), optional Int8 (Dense flag).
                // Mark view-following Int64 / Int8 fields as IsViewMetadata so the
                // host-side dispatch counts only the user-visible C# fields.
                int clrFieldCounter = 0;
                int viewMetadataPhase = 0; // 0=idle, 1=after view ptr, 2=after Int64
                string lastViewBindingName = "";
                for (int fi = 0; fi < st.NumFields; fi++)
                {
                    var fieldType = st.Fields[fi];
                    bool isView = IsViewFieldType(fieldType);
                    bool isViewMetadata = false;
                    if (isView)
                    {
                        viewMetadataPhase = 1;
                    }
                    else if (viewMetadataPhase == 1)
                    {
                        // ArrayView wrapper expansion: View → Int64 (length) → optional
                        // Int8 (Dense flag). Mark Int64 as view metadata regardless of
                        // position. The WGSL backend uses an isLastField heuristic to
                        // disambiguate Length from a trailing scalar reduce-value, but
                        // GLSL falls through to a standard 2D-view stride emit on any
                        // unmatched field, generating undefined `u_param{N}_stride[]`
                        // references — so we must claim every Int64-after-view as
                        // metadata to suppress the fallthrough.
                        string typeStr = fieldType.ToString();
                        if (typeStr.Contains("Int64"))
                        {
                            isViewMetadata = true;
                            viewMetadataPhase = 2;
                        }
                        else
                        {
                            viewMetadataPhase = 0;
                        }
                    }
                    else if (viewMetadataPhase == 2)
                    {
                        string typeStr = fieldType.ToString();
                        if (typeStr.Contains("Int8"))
                        {
                            isViewMetadata = true;
                            viewMetadataPhase = 0;
                        }
                        else
                        {
                            viewMetadataPhase = 0;
                        }
                    }

                    bool isScalar = !isView && !isViewMetadata && fieldType is PrimitiveType;

                    // ClrFieldIndex maps an IR view field to its C# wrapper index.
                    // Each view-leading position advances the counter; metadata
                    // doesn't advance; pure scalar fields also advance (they are
                    // their own C# field).
                    int clrIdx = (isView || isScalar) ? clrFieldCounter : -1;
                    if (isView || isScalar) clrFieldCounter++;

                    // Metadata fields share the binding name of their associated view —
                    // their length / Dense-flag value comes from that view's `_length`
                    // uniform. Without this aliasing, the kernel emit references
                    // `u_param{N}_f{metadata_fi}_length` which is never declared.
                    string bindingName = isViewMetadata && !string.IsNullOrEmpty(lastViewBindingName)
                        ? lastViewBindingName
                        : $"u_param{param.Index}_f{fi}";
                    var info = new BodyStructFieldInfoGL
                    {
                        FieldIndex = fi,
                        FieldType = fieldType,
                        IsView = isView,
                        IsScalar = isScalar,
                        IsViewMetadata = isViewMetadata,
                        ClrFieldIndex = clrIdx,
                        SyntheticParamIndex = (param.Index + 1) * 1000 + fi,
                        BindingName = bindingName,
                        ClrFieldName = (clrFields != null && clrIdx >= 0 && clrIdx < clrFields.Count)
                            ? clrFields[clrIdx].Name : $"field_{fi}",
                        ClrFieldType = (clrFields != null && clrIdx >= 0 && clrIdx < clrFields.Count)
                            ? clrFields[clrIdx].Field.FieldType : null,
                    };
                    if (isView)
                        lastViewBindingName = bindingName;

                    if (isView)
                    {
                        // Resolve the view element type (matches WebGPU's resolution path).
                        TypeNode? elemType = null;
                        if (fieldType is ViewType vt) elemType = vt.ElementType;
                        else if (fieldType is StructureType wrapSt && wrapSt.NumFields > 0)
                        {
                            // ArrayView1D wrapper — Field 0 is the inner ViewType (or PointerType post-LowerViews).
                            if (wrapSt.Fields[0] is ViewType innerVt) elemType = innerVt.ElementType;
                            else if (wrapSt.Fields[0] is PointerType innerPt) elemType = innerPt.ElementType;
                        }
                        info.ViewElementType = elemType;

                        // Default GLSL element type (mirrors GetBufferElementType but specialized for body-struct fields).
                        if (elemType is PrimitiveType ept)
                        {
                            switch (ept.BasicValueType)
                            {
                                case BasicValueType.Int8:
                                    info.SubWordElemSize = 1;
                                    info.GlslElementType = "int";
                                    if (info.ClrFieldType?.IsGenericType == true &&
                                        info.ClrFieldType.GetGenericArguments()[0] == typeof(byte))
                                        info.IsUnsignedSubWord = true;
                                    break;
                                case BasicValueType.Int16:
                                    info.SubWordElemSize = 2;
                                    info.GlslElementType = "int";
                                    if (info.ClrFieldType?.IsGenericType == true &&
                                        info.ClrFieldType.GetGenericArguments()[0] == typeof(ushort))
                                        info.IsUnsignedSubWord = true;
                                    break;
                                case BasicValueType.Float16:
                                    info.SubWordElemSize = 2;
                                    info.GlslElementType = "int";
                                    info.IsFloat16 = true;
                                    break;
                                case BasicValueType.BFloat16:
                                    info.SubWordElemSize = 2;
                                    info.GlslElementType = "int";
                                    info.IsBFloat16 = true;
                                    break;
                                case BasicValueType.Float8E4M3:
                                    info.SubWordElemSize = 1;       // 1-byte FP8, 4 per R32I texel
                                    info.GlslElementType = "int";
                                    info.IsFloat8 = true;
                                    info.IsFloat8E4M3 = true;
                                    break;
                                case BasicValueType.Float8E5M2:
                                    info.SubWordElemSize = 1;
                                    info.GlslElementType = "int";
                                    info.IsFloat8 = true;
                                    info.IsFloat8E4M3 = false;
                                    break;
                                case BasicValueType.Float4E2M1:
                                    info.SubWordElemSize = 1;       // 1-byte FP4 (4-bit low nibble), 4 per R32I texel
                                    info.GlslElementType = "int";
                                    info.IsFloat4 = true;
                                    break;
                                case BasicValueType.QInt4:
                                    // Packed 4-bit int (8 nibbles per R32I texel), as a direct QInt4 view parameter. Without this
                                    // case a QInt4 / QUInt4 view in a user struct read texel[i] whole for element i (no nibble
                                    // extract; 5.4.61). QInt4 and QUInt4 share the IR type: the sign comes
                                    // from the .NET field type.
                                    info.SubWordElemSize = 1;
                                    info.GlslElementType = "int";
                                    info.IsQInt4 = true;
                                    if (info.ClrFieldType?.IsGenericType == true &&
                                        info.ClrFieldType.GetGenericArguments()[0] == typeof(QUInt4))
                                        info.IsUnsignedSubWord = true;
                                    break;
                                case BasicValueType.Float32:
                                    info.GlslElementType = "float";
                                    break;
                                case BasicValueType.Int32:
                                default:
                                    info.GlslElementType = "int";
                                    break;
                                case BasicValueType.Float64:
                                case BasicValueType.Int64:
                                    // V1 throws clean error; v2 follow-up adds emulated 64-bit body-struct fields.
                                    throw new NotSupportedException(
                                        $"WebGL body-struct field '{info.ClrFieldName}' is ArrayView<{ept.BasicValueType}> " +
                                        $"on body-struct param {param.Index}. Emulated 64-bit body-struct view fields " +
                                        $"are not supported in this rc — use separate ArrayView<long>/ArrayView<double> " +
                                        $"kernel parameters or wrap them outside the body struct. Tracked as v2 follow-up.");
                            }
                        }
                    }

                    fields.Add(info);
                }

                _bodyStructParamsGL[param.Index] = fields;
                _bodyStructTypesToSkip.Add(st.Id);
                _generatorArgs.BodyStructTypeIdsToSkip.Add(st.Id);
            }
        }

        #endregion

        #region Parameter Declarations

        private void EmitParameterDeclarations()
        {
            int paramOffset = KernelParamOffset;
            int bindingIndex = 0;

            // Emit dimension uniforms for multi-dimensional kernels
            if (EntryPoint.IndexType == IndexType.Index2D || EntryPoint.IndexType == IndexType.Index3D)
            {
                Builder.AppendLine("uniform highp int u_dimWidth; // grid X dimension");
                Builder.AppendLine("uniform highp int u_dimHeight; // grid Y dimension");
            }

            // The grid/group size uniforms (u_gridDim*, u_groupDim*) are declared by WebGLBackend at the top of the
            // shader, before the [NoInlining] helpers, which read them too (GLSLCodeGenerator device constants).

            // An explicitly grouped kernel's Index1D/2D/3D argument, one int uniform per component (SetupIndexVariables)
            for (int c = 0; c < ExplicitIndexComponents; c++)
                Builder.AppendLine($"uniform highp int u_param0_f{c}; // component {c} of the Index argument");

            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                // === Body struct early-out ===
                // Body structs (struct param with 2+ ArrayView fields) are decomposed into
                // one sampler binding per view field. This must run BEFORE IsMultiDim because
                // the existing NumFields∈{3,4,6} heuristic mis-classifies them as fake 1D/2D/3D
                // ArrayView wrappers. Single-ArrayView wrappers (3 fields) and ArrayView1D
                // wrappers continue to flow through the existing single-binding path —
                // IsBodyStruct only returns true for viewFieldCount >= 2.
                if (_bodyStructParamsGL.TryGetValue(param.Index, out var bsFields))
                {
                    bindingIndex = EmitBodyStructDeclarations(param.Index, bsFields, bindingIndex);
                    continue;
                }

                var type = param.ParameterType;
                IsMultiDim(type, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);
                var elementType = UnwrapType(type);
                bool isStruct = elementType is StructureType && !isView;

                if (isView || type is ViewType)
                {
                    // Array-like parameter: use a highp sampler or SSBO-like mechanism
                    // In WebGL2, we use a uniform sampler for input and TF varying for output
                    // The element decides (UnwrapType looks through the container struct of an ArrayView2D/3D, itself a StructureType
                    // in the IR). A 2D / 3D view of structs was excluded here and its element load was one texel (invalid GLSL).
                    bool isStructBuffer = TryRegisterStructBuffer(param.Index, elementType);

                    string glslType;
                    if (isStructBuffer)
                    {
                        // Struct element buffer: flatten to per-field layout
                        // All data stored as R32I texture, reinterpret float fields with intBitsToFloat
                        glslType = "int"; // R32I texture for raw bit access
                    }
                    else
                    {
                        glslType = GetBufferElementType(elementType);
                    }

                    // Track sub-word element types (Int16, etc.)
                    // GLSL has no 16-bit types; texels are 32-bit.
                    // Sub-word views pack 2 shorts per texel, requiring extraction in shader.
                    if (elementType is PrimitiveType swPt)
                    {
                        if (swPt.BasicValueType == BasicValueType.Int8)
                        {
                            _subWordParams[param.Index] = 1;
                            glslType = "int"; // Force R32I for packed byte data
                            // Detect unsigned (byte) via CLR param type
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
                        else if (swPt.BasicValueType == BasicValueType.Int16)
                        {
                            _subWordParams[param.Index] = 2;
                            glslType = "int"; // Force R32I texture for packed sub-word data
                            // Detect unsigned (ushort) via CLR param type
                            int userIdx = param.Index - KernelParamOffset;
                            if (userIdx >= 0 && userIdx < EntryPoint.Parameters.Count)
                            {
                                var clrType = EntryPoint.Parameters[userIdx];
                                if (clrType.IsGenericType)
                                {
                                    var genArgs = clrType.GetGenericArguments();
                                    if (genArgs.Length > 0 && genArgs[0] == typeof(ushort))
                                        _subWordUnsignedParams.Add(param.Index);
                                }
                            }
                        }
                        else if (swPt.BasicValueType == BasicValueType.Float16)
                        {
                            _subWordParams[param.Index] = 2; // WebGL has no native f16
                            _subWordFloat16Params.Add(param.Index);
                            glslType = "int"; // Force R32I texture for packed sub-word bit data
                        }
                        else if (swPt.BasicValueType == BasicValueType.BFloat16)
                        {
                            _subWordParams[param.Index] = 2; // WebGL has no native bf16
                            _subWordBFloat16Params.Add(param.Index);
                            glslType = "int"; // Force R32I texture for packed sub-word bit data
                        }
                        else if (swPt.BasicValueType == BasicValueType.Float8E4M3 ||
                                 swPt.BasicValueType == BasicValueType.Float8E5M2)
                        {
                            _subWordParams[param.Index] = 1; // FP8 = 1 byte (4 per texel)
                            _subWordFloat8Params[param.Index] = swPt.BasicValueType == BasicValueType.Float8E4M3;
                            glslType = "int"; // Force R32I texture for packed sub-word bit data
                        }
                        else if (swPt.BasicValueType == BasicValueType.Float4E2M1)
                        {
                            _subWordParams[param.Index] = 1; // FP4 = 1 byte storage (4-bit low nibble, 4 per texel)
                            _subWordFloat4Params.Add(param.Index);
                            glslType = "int"; // Force R32I texture for packed sub-word bit data
                        }
                        else if (swPt.BasicValueType == BasicValueType.QInt4)
                        {
                            _subWordParams[param.Index] = 1; // registers as sub-word; the QInt4 tag routes Load to the 8-per-texel nibble path
                            _subWordQInt4Params.Add(param.Index);
                            glslType = "int"; // Force R32I texture for packed sub-word bit data
                            // Detect unsigned (QUInt4) via CLR param type - QInt4/QUInt4 share
                            // BasicValueType.QInt4; QUInt4 must zero-extend (0..15), not sign-extend.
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
                    }

                    // Only declare a sampler uniform for buffers that are actually READ.
                    // Output-only buffers (only in _outputParamIndices, not in _inputParamIndices)
                    // must NOT get sampler uniforms — WebGL2 generates GL_INVALID_OPERATION
                    // when an active sampler has no valid texture bound at draw time.
                    bool isInputBuffer = _inputParamIndices.Contains(param.Index);

                    if (isInputBuffer)
                    {
                        // Input buffer: use a uniform sampler (TBO emulated as texture)
                        // Use isampler2D for int/struct buffers, usampler2D for uint, sampler2D for float
                        string samplerType = glslType switch
                        {
                            "int" => "isampler2D",
                            "uint" => "usampler2D",
                            _ => "sampler2D"
                        };
                        Builder.AppendLine($"uniform highp {samplerType} u_param{param.Index}; // buffer param[{param.Index}]{(isStructBuffer ? " (struct, flattened)" : "")}");
                        // Tile width for 2D texture tiling (supports buffers > MAX_TEXTURE_SIZE)
                        Builder.AppendLine($"uniform highp int u_param{param.Index}_tileW;");
                        // SubView element offset — added to texelFetch indices for SubView buffers
                        Builder.AppendLine($"uniform highp int u_param{param.Index}_offset;");
                    }
                    _parameterBindings.Add(new KernelParameterBinding(param.Index, bindingIndex++, KernelParamKind.Buffer, glslType,
                        structFieldCount: isStructBuffer ? _structFieldCounts[param.Index] : 0));
                    _generatorArgs.ParameterBindings.Add(_parameterBindings[^1]);
                    _bufferGlslTypes[param.Index] = glslType;

                    if (isStructBuffer)
                    {
                        // Emit length uniform for struct buffers (element count, not texel count)
                        Builder.AppendLine($"uniform highp int u_param{param.Index}_length; // struct element count");
                    }
                    else
                    {
                        // Emit length uniform for all view params so GetViewLength can reference it
                        Builder.AppendLine($"uniform highp int u_param{param.Index}_length; // element count");
                    }

                    // Multi-dim stride buffer
                    if (isMultiDim && (is2DView || is3DView))
                    {
                        int strideCount = is3DView ? 3 : 2;
                        Builder.AppendLine($"uniform highp int u_param{param.Index}_stride[{strideCount}]; // stride");
                        _parameterBindings.Add(new KernelParameterBinding(param.Index, bindingIndex++, KernelParamKind.Stride, "int"));
                        _generatorArgs.ParameterBindings.Add(_parameterBindings[^1]);
                    }
                }
                else if (isStruct)
                {
                    // Struct parameter: UBO (no precision qualifier allowed on structs)
                    string glslType = TypeGenerator[elementType];
                    Builder.AppendLine($"uniform {glslType} u_param{param.Index}; // struct param[{param.Index}]");
                    _parameterBindings.Add(new KernelParameterBinding(param.Index, bindingIndex++, KernelParamKind.Scalar, glslType));
                    _generatorArgs.ParameterBindings.Add(_parameterBindings[^1]);
                }
                else
                {
                    // Scalar parameter
                    string glslType = TypeGenerator[elementType];

                    if (_emulatedF64Params.Contains(param.Index))
                    {
                        // f64 emulation: pass as 2 uint uniforms
                        Builder.AppendLine($"uniform highp uint u_param{param.Index}_lo; // emu_f64 low bits");
                        Builder.AppendLine($"uniform highp uint u_param{param.Index}_hi; // emu_f64 high bits");
                        _parameterBindings.Add(new KernelParameterBinding(param.Index, bindingIndex++, KernelParamKind.EmulatedF64, "uint"));
                        _generatorArgs.ParameterBindings.Add(_parameterBindings[^1]);
                    }
                    else if (_emulatedI64Params.Contains(param.Index))
                    {
                        // i64 emulation: pass as 2 uint uniforms
                        Builder.AppendLine($"uniform highp uint u_param{param.Index}_lo; // emu_i64 low bits");
                        Builder.AppendLine($"uniform highp uint u_param{param.Index}_hi; // emu_i64 high bits");
                        _parameterBindings.Add(new KernelParameterBinding(param.Index, bindingIndex++, KernelParamKind.EmulatedI64, "uint"));
                        _generatorArgs.ParameterBindings.Add(_parameterBindings[^1]);
                    }
                    else
                    {
                        Builder.AppendLine($"uniform {GlslUniformPrecision(glslType)}{glslType} u_param{param.Index}; // scalar param[{param.Index}]");
                        _parameterBindings.Add(new KernelParameterBinding(param.Index, bindingIndex++, KernelParamKind.Scalar, glslType));
                        _generatorArgs.ParameterBindings.Add(_parameterBindings[^1]);
                    }
                }
            }

            Builder.AppendLine();
        }

        /// <summary>
        /// Emits per-field uniform declarations for a body-struct kernel parameter.
        /// Each ArrayView field gets its own sampler (`u_param{N}_f{M}`) plus the
        /// standard `_tileW`, `_offset`, `_length` companion uniforms — same shape as
        /// a single-view param, just keyed by the synthetic param index.
        /// Scalar fields of a body struct are emitted as primitive uniforms
        /// (`u_param{N}_f{M}`) using the existing scalar uniform path.
        /// </summary>
        private int EmitBodyStructDeclarations(int paramIndex, List<BodyStructFieldInfoGL> fields, int bindingIndex)
        {
            // Whether each field is read or written by the kernel; computed by
            // AnalyzeInputBuffers / AnalyzeOutputBuffers via synthetic param indices.
            // (Falls back to "input" if not resolved — the existing single-view path
            // does the same thing for parameters with no detected store target.)
            foreach (var f in fields)
            {
                // Suppress emit for ArrayView1D wrapper metadata (Length / Dense flag).
                // These are only present in the IR layout — the per-field length
                // uniform we emit covers the host's needs.
                if (f.IsViewMetadata) continue;

                int synth = f.SyntheticParamIndex;
                if (f.IsView && TryRegisterStructBuffer(synth, f.ViewElementType))
                    f.GlslElementType = "int"; // R32I texture for raw bit access, as for a view parameter of structs

                // Add manifest entry for runtime dispatch decomposition.
                bool isOutputForManifest = _outputParamIndices.Contains(synth);
                _generatorArgs.BodyStructManifest.Add(new BodyStructBindingEntry
                {
                    ParamIndex = paramIndex,
                    FieldIndex = f.FieldIndex,
                    ClrFieldIndex = f.ClrFieldIndex,
                    SyntheticParamIndex = synth,
                    BindingName = f.BindingName,
                    GlslElementType = f.GlslElementType,
                    IsView = f.IsView,
                    IsScalar = f.IsScalar,
                    SubWordElemSize = f.SubWordElemSize,
                    IsUnsignedSubWord = f.IsUnsignedSubWord,
                    IsFloat16 = f.IsFloat16,
                    IsBFloat16 = f.IsBFloat16,
                    IsOutputBuffer = isOutputForManifest,
                    ClrFieldName = f.ClrFieldName,
                });

                if (f.IsView)
                {
                    bool isInputBuffer = _inputParamIndices.Contains(synth);
                    bool isOutputBuffer = _outputParamIndices.Contains(synth);

                    // Default to input if neither analyzer marked it (read-implicit; matches
                    // the single-view path). Output-only buffers never get a sampler uniform.
                    if (!isInputBuffer && !isOutputBuffer) isInputBuffer = true;

                    string glslType = f.GlslElementType;

                    // Register binding name override so all texelFetch / TF varying sites
                    // resolve `u_param{synthIdx}` to the actual `u_param{realN}_f{M}` name.
                    _bodyStructFieldBindingNames[synth] = f.BindingName;
                    _bufferGlslTypes[synth] = glslType;

                    // Track sub-word tagging on the synthetic index so the existing
                    // sub-word texelFetch + shift+mask machinery picks up body-struct
                    // fields without per-site changes.
                    if (f.SubWordElemSize > 0)
                    {
                        _subWordParams[synth] = f.SubWordElemSize;
                        if (f.IsUnsignedSubWord) _subWordUnsignedParams.Add(synth);
                        if (f.IsFloat16) _subWordFloat16Params.Add(synth);
                        if (f.IsBFloat16) _subWordBFloat16Params.Add(synth);
                        if (f.IsFloat8) _subWordFloat8Params[synth] = f.IsFloat8E4M3;
                        if (f.IsFloat4) _subWordFloat4Params.Add(synth);
                        if (f.IsQInt4) _subWordQInt4Params.Add(synth);
                    }

                    if (isInputBuffer)
                    {
                        string samplerType = glslType switch
                        {
                            "int" => "isampler2D",
                            "uint" => "usampler2D",
                            _ => "sampler2D"
                        };
                        Builder.AppendLine($"uniform highp {samplerType} {f.BindingName}; // body-struct field {paramIndex}.{f.ClrFieldName}");
                        Builder.AppendLine($"uniform highp int {f.BindingName}_tileW;");
                        Builder.AppendLine($"uniform highp int {f.BindingName}_offset;");
                    }
                    Builder.AppendLine($"uniform highp int {f.BindingName}_length;");

                    var binding = new KernelParameterBinding(
                        paramIndex: synth,
                        bindingIndex: bindingIndex++,
                        kind: KernelParamKind.Buffer,
                        glslType: glslType,
                        structFieldCount: _structFieldCounts.GetValueOrDefault(synth));
                    _parameterBindings.Add(binding);
                    _generatorArgs.ParameterBindings.Add(binding);
                }
                else if (f.IsScalar)
                {
                    // Body-struct primitive scalar field: standard uniform.
                    string scalarGlsl = TypeGenerator[f.FieldType];
                    Builder.AppendLine($"uniform {GlslUniformPrecision(scalarGlsl)}{scalarGlsl} {f.BindingName}; // body-struct scalar {paramIndex}.{f.ClrFieldName}");
                    var binding = new KernelParameterBinding(
                        paramIndex: synth,
                        bindingIndex: bindingIndex++,
                        kind: KernelParamKind.Scalar,
                        glslType: scalarGlsl);
                    _parameterBindings.Add(binding);
                    _generatorArgs.ParameterBindings.Add(binding);
                }
                else
                {
                    // Body-struct field that's neither view nor primitive scalar.
                    // E.g. nested struct or unsupported shape. v1 throws clear error.
                    throw new NotSupportedException(
                        $"WebGL body-struct field '{f.ClrFieldName}' on param {paramIndex} has unsupported type " +
                        $"{f.FieldType}. v1 supports ArrayView fields and primitive scalar fields only. " +
                        $"Tracked as v2 follow-up.");
                }
            }
            return bindingIndex;
        }

        private string GetBufferElementType(TypeNode elementType)
        {
            if (elementType is PrimitiveType pt)
            {
                return pt.BasicValueType switch
                {
                    BasicValueType.Float32 => "float",
                    BasicValueType.Int32 => "int",
                    BasicValueType.Int16 => "int",
                    BasicValueType.Int8 => "int",
                    BasicValueType.Float64 when Backend.EnableF64Emulation => "uint",
                    BasicValueType.Int64 when Backend.EnableI64Emulation => "uint",
                    _ => "float"
                };
            }
            return TypeGenerator[elementType];
        }

        /// <summary>
        /// Returns the GLSL type + emulation shape for ONE flattened struct leaf field.
        /// Mirrors <see cref="GetBufferElementType"/>'s primitive mapping but additionally
        /// flags Int64/Float64 fields under emulation: their true register type is uvec2
        /// (or vec2/vec4 for f64) - a scalar "uint" is only their IEEE-bits storage shape,
        /// one component at a time. Callers that declare/store a struct field must treat
        /// such a field as TWO separate uint slots (lo/hi), exactly like the existing
        /// non-struct emulated-64-bit buffer/param path - see EmitOutputVaryings and the
        /// struct branch of GenerateCode(Store). Using the scalar "uint" directly for a
        /// 64-bit field's TF varying declaration produces "cannot convert from highp
        /// 2-component vector of uint to flat out highp uint" at shader compile time.
        /// </summary>
        private (string GlslType, bool IsEmulated64, bool IsF64) GetStructFieldInfo(TypeNode fieldType)
        {
            if (fieldType is PrimitiveType pt)
            {
                if (pt.BasicValueType == BasicValueType.Float64 && Backend.EnableF64Emulation)
                    return ("uint", true, true);
                if (pt.BasicValueType == BasicValueType.Int64 && Backend.EnableI64Emulation)
                    return ("uint", true, false);
                return (GetBufferElementType(fieldType), false, false);
            }
            return (TypeGenerator[fieldType], false, false);
        }

        /// <summary>
        /// The GLSL type + emulated-64-bit shape of each flattened struct leaf field, in field order
        /// (see <see cref="GenerateStructFieldPaths"/>).
        /// </summary>
        private List<(string GlslType, bool IsEmulated64, bool IsF64)> FlattenStructFields(TypeNode type)
            => GenerateStructFieldPaths(type).Select(l => (l.GlslType, l.IsEmulated64, l.IsF64)).ToList();

        /// <summary>
        /// One flattened leaf field of a struct buffer element: its GLSL access path, GLSL type,
        /// emulated-64-bit shape, and its real byte LAYOUT inside the element (ILGPU's
        /// <see cref="StructureType.GetOffset"/>, which matches the managed struct the host
        /// uploads byte for byte - including alignment padding, e.g. <c>{ int; long; }</c> puts the
        /// long at byte 8, not 4).
        /// </summary>
        private readonly record struct StructLeaf(
            string Path, string GlslType, bool IsEmulated64, bool IsF64, int ByteOffset, int ByteSize,
            BasicValueType Basic);

        /// <summary>
        /// Recursively flattens a struct element type into its leaves, in field order.
        /// For OuterStruct { InnerStruct { float Val }, int ID }:
        ///   → [(".field_0.field_0", "float", offset 0, size 4), (".field_1", "int", offset 4, size 4)]
        /// </summary>
        private List<StructLeaf> GenerateStructFieldPaths(TypeNode type, string prefix = "", int baseOffset = 0)
        {
            var result = new List<StructLeaf>();
            if (type is StructureType st)
            {
                for (int fieldIdx = 0; fieldIdx < st.NumFields; fieldIdx++)
                {
                    var fieldType = st.Fields[fieldIdx];
                    string fieldPath = $"{prefix}.field_{fieldIdx}";
                    int fieldOffset = baseOffset + st.GetOffset(new FieldAccess(fieldIdx));
                    if (fieldType is StructureType nested)
                        result.AddRange(GenerateStructFieldPaths(nested, fieldPath, fieldOffset));
                    else
                    {
                        var info = GetStructFieldInfo(fieldType);
                        result.Add(new StructLeaf(fieldPath, info.GlslType, info.IsEmulated64, info.IsF64, fieldOffset, fieldType.Size,
                            (fieldType as PrimitiveType)?.BasicValueType ?? BasicValueType.None));
                    }
                }
            }
            else
            {
                var info = GetStructFieldInfo(type);
                result.Add(new StructLeaf(prefix, info.GlslType, info.IsEmulated64, info.IsF64, baseOffset, type.Size,
                    (type as PrimitiveType)?.BasicValueType ?? BasicValueType.None));
            }
            return result;
        }

        #endregion

        #region Output Varyings (Transform Feedback)

        /// <summary>
        /// The varyings of an output struct buffer, one per leaf field. A 64-bit emulated field (Int64 / Float64) needs TWO uint
        /// varyings (lo / hi), as a plain 64-bit buffer does: its register type (uvec2 / vec2 / vec4) does not fit a scalar one.
        /// </summary>
        private void EmitStructOutputVaryings(int key, string namePrefix, int fieldCount, ref int outIndex)
        {
            var fieldTypes = _structFieldTypes[key];
            // The real byte layout travels with each varying so glWorker.js places every
            // field where the managed struct has it (padding included).
            var structElemType = _structElementTypes[key];
            var structLeaves = GenerateStructFieldPaths(structElemType);
            int structByteSize = structElemType.Size;
            for (int fi = 0; fi < fieldCount; fi++)
            {
                var (fieldGlslType, isFieldEmu64, _) = fieldTypes[fi];
                var layout = (Offset: structLeaves[fi].ByteOffset, Size: structLeaves[fi].ByteSize);
                if (isFieldEmu64)
                {
                    string loName = $"{namePrefix}_f{fi}_lo";
                    string hiName = $"{namePrefix}_f{fi}_hi";
                    Builder.AppendLine($"flat out highp uint {loName}; // TF output for param[{key}] field {fi} (emu 64-bit lo)");
                    Builder.AppendLine($"flat out highp uint {hiName}; // TF output for param[{key}] field {fi} (emu 64-bit hi)");
                    var loInfo = new OutputVaryingInfo(key, outIndex++, loName, "uint",
                        isEmulated: true, emulatedSuffix: "lo", fieldIndex: fi)
                    { FieldByteOffset = layout.Offset, FieldByteSize = layout.Size, StructByteSize = structByteSize };
                    var hiInfo = new OutputVaryingInfo(key, outIndex++, hiName, "uint",
                        isEmulated: true, emulatedSuffix: "hi", fieldIndex: fi)
                    { FieldByteOffset = layout.Offset, FieldByteSize = layout.Size, StructByteSize = structByteSize };
                    _outputVaryings.Add(loInfo);
                    _outputVaryings.Add(hiInfo);
                    _generatorArgs.OutputVaryings.Add(loInfo);
                    _generatorArgs.OutputVaryings.Add(hiInfo);
                    continue;
                }
                bool needsFlat = fieldGlslType != "float";
                string flatPrefix = needsFlat ? "flat " : "";
                string varyingName = $"{namePrefix}_f{fi}";
                Builder.AppendLine($"{flatPrefix}out highp {fieldGlslType} {varyingName}; // TF output for param[{key}] field {fi}");
                var varyingInfo = new OutputVaryingInfo(key, outIndex++, varyingName, fieldGlslType, fieldIndex: fi)
                { FieldByteOffset = layout.Offset, FieldByteSize = layout.Size, StructByteSize = structByteSize };
                _outputVaryings.Add(varyingInfo);
                _generatorArgs.OutputVaryings.Add(varyingInfo);
            }
        }

        private void EmitOutputVaryings()
        {
            // For Transform Feedback, output buffers must be declared as 'out' varyings
            // The runtime will configure TF to capture these
            int paramOffset = KernelParamOffset;
            int outIndex = 0;

            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                // Body-struct early-out: emit one TF varying per OUTPUT view field, keyed
                // by synthetic param index so the Store path's _singleStoreIndex /
                // _storeSlotIndex lookups find the correct varying.
                if (_bodyStructParamsGL.TryGetValue(param.Index, out var bsFields))
                {
                    foreach (var f in bsFields)
                    {
                        if (!f.IsView) continue;
                        if (!_outputParamIndices.Contains(f.SyntheticParamIndex)) continue;

                        string fieldGlslType = f.GlslElementType;
                        bool needsFlat = fieldGlslType != "float";
                        string flatPrefix = needsFlat ? "flat " : "";
                        string varyingName = $"tf_out_{param.Index}_f{f.FieldIndex}";
                        if (_structFieldCounts.TryGetValue(f.SyntheticParamIndex, out int structFields) && structFields > 0)
                        {
                            EmitStructOutputVaryings(f.SyntheticParamIndex, varyingName, structFields, ref outIndex);
                            continue;
                        }

                        int storeCount = _outputStoreCount.GetValueOrDefault(f.SyntheticParamIndex, 1);
                        if (storeCount > 1)
                        {
                            for (int slot = 0; slot < storeCount; slot++)
                            {
                                string slotName = $"{varyingName}_s{slot}";
                                Builder.AppendLine($"{flatPrefix}out highp {fieldGlslType} {slotName}; // body-struct TF param[{param.Index}] field {f.FieldIndex} slot {slot}/{storeCount}");
                                var slotInfo = new OutputVaryingInfo(f.SyntheticParamIndex, outIndex++, slotName, fieldGlslType, storeSlot: slot, storeCount: storeCount);
                                _outputVaryings.Add(slotInfo);
                                _generatorArgs.OutputVaryings.Add(slotInfo);
                            }
                        }
                        else
                        {
                            Builder.AppendLine($"{flatPrefix}out highp {fieldGlslType} {varyingName}; // body-struct TF param[{param.Index}] field {f.FieldIndex}");
                            var info = new OutputVaryingInfo(f.SyntheticParamIndex, outIndex++, varyingName, fieldGlslType);
                            _outputVaryings.Add(info);
                            _generatorArgs.OutputVaryings.Add(info);
                        }
                    }
                    continue;
                }

                var type = param.ParameterType;
                // Use the same detection as EmitParameterDeclarations — ArrayView2D/3D
                // appear as struct types in the IR, not ViewType, so we need IsMultiDim
                IsMultiDim(type, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);

                if (isView || type is ViewType || type is PointerType)
                {
                    // Only emit TF varyings for buffer params that actually have Store targets.
                    // Read-only input buffers don't need TF outputs, and including them wastes
                    // TF slots and causes interleaving bugs in multi-buffer readback.
                    if (!_outputParamIndices.Contains(param.Index))
                        continue;

                    // Atomic-only params get a special "vote" TF varying instead of a direct-write varying.
                    // Each thread emits its increment amount; JS sums all votes and adds to buffer[element].
                    if (_atomicParamIndices.Contains(param.Index) && !_outputStoreCount.ContainsKey(param.Index))
                    {
                        string glslType = _bufferGlslTypes.TryGetValue(param.Index, out var cachedType) ? cachedType : "int";
                        bool needsFlat = glslType != "float";
                        string flatPrefix = needsFlat ? "flat " : "";
                        string varyingName = $"tf_atomic_vote_{param.Index}";
                        Builder.AppendLine($"{flatPrefix}out highp {glslType} {varyingName}; // atomic vote for param[{param.Index}]");
                        var varyingInfo = new OutputVaryingInfo(param.Index, outIndex++, varyingName, glslType, isAtomicVote: true);
                        _outputVaryings.Add(varyingInfo);
                        _generatorArgs.OutputVaryings.Add(varyingInfo);
                        continue;
                    }

                    var elementType = UnwrapType(type);
                    bool isEmulatedF64 = _emulatedF64Params.Contains(param.Index);
                    bool isEmulatedI64 = _emulatedI64Params.Contains(param.Index);

                    if (isEmulatedF64 || isEmulatedI64)
                    {
                        // Emulated 64-bit types need TWO uint TF outputs (lo and hi words) per
                        // store slot. A thread that stores MULTIPLE elements into this buffer
                        // (positional multi-store, e.g. digest[base+0..3] = o0..o3) needs one
                        // lo/hi PAIR per slot, not one pair for the whole param - this branch
                        // used to always emit exactly one pair regardless of _outputStoreCount,
                        // so every store after the first silently overwrote the same TF varyings
                        // and only the LAST store's value ever reached the host (discovered
                        // 2026-09-22 chasing Blake2b.Compress's apparent "ref write-back" bug -
                        // it was never about ref params or the fn-def call path at all; a
                        // minimal ulong[8]-positional-store repro with no ref params, no loop,
                        // no NoInlining call reproduced it standalone).
                        int emuStoreCount = _outputStoreCount.GetValueOrDefault(param.Index, 1);
                        if (emuStoreCount > 1)
                        {
                            for (int slot = 0; slot < emuStoreCount; slot++)
                            {
                                string loName = $"tf_out_{param.Index}_s{slot}_lo";
                                string hiName = $"tf_out_{param.Index}_s{slot}_hi";
                                Builder.AppendLine($"flat out highp uint {loName}; // TF output for param[{param.Index}] slot {slot}/{emuStoreCount} (emu 64-bit lo)");
                                Builder.AppendLine($"flat out highp uint {hiName}; // TF output for param[{param.Index}] slot {slot}/{emuStoreCount} (emu 64-bit hi)");
                                var loSlotInfo = new OutputVaryingInfo(param.Index, outIndex++, loName, "uint",
                                    isEmulated: true, emulatedSuffix: "lo", storeSlot: slot, storeCount: emuStoreCount);
                                var hiSlotInfo = new OutputVaryingInfo(param.Index, outIndex++, hiName, "uint",
                                    isEmulated: true, emulatedSuffix: "hi", storeSlot: slot, storeCount: emuStoreCount);
                                _outputVaryings.Add(loSlotInfo);
                                _outputVaryings.Add(hiSlotInfo);
                                _generatorArgs.OutputVaryings.Add(loSlotInfo);
                                _generatorArgs.OutputVaryings.Add(hiSlotInfo);
                            }
                        }
                        else
                        {
                            Builder.AppendLine($"flat out highp uint tf_out_{param.Index}_lo; // TF output for param[{param.Index}] (emu 64-bit lo)");
                            Builder.AppendLine($"flat out highp uint tf_out_{param.Index}_hi; // TF output for param[{param.Index}] (emu 64-bit hi)");
                            var loInfo = new OutputVaryingInfo(param.Index, outIndex++, $"tf_out_{param.Index}_lo", "uint",
                                isEmulated: true, emulatedSuffix: "lo");
                            var hiInfo = new OutputVaryingInfo(param.Index, outIndex++, $"tf_out_{param.Index}_hi", "uint",
                                isEmulated: true, emulatedSuffix: "hi");
                            _outputVaryings.Add(loInfo);
                            _outputVaryings.Add(hiInfo);
                            _generatorArgs.OutputVaryings.Add(loInfo);
                            _generatorArgs.OutputVaryings.Add(hiInfo);
                        }
                    }
                    else if (_structFieldCounts.TryGetValue(param.Index, out var fieldCount) && fieldCount > 0)
                    {
                        EmitStructOutputVaryings(param.Index, $"tf_out_{param.Index}", fieldCount, ref outIndex);
                    }
                    else
                    {
                        // Use the already-computed GLSL type from EmitParameterDeclarations,
                        // which correctly handles 2D/3D views (StructureType in IR).
                        // Falling back to GetBufferElementType(UnwrapType) for safety.
                        string glslType = _bufferGlslTypes.TryGetValue(param.Index, out var cached)
                            ? cached
                            : GetBufferElementType(UnwrapType(type));

                        // TF varyings must be flat for non-float types AND structs (which may contain int fields)
                        bool needsFlat = glslType != "float";
                        string flatPrefix = needsFlat ? "flat " : "";
                        // GLSL ES 3.0: precision qualifiers are illegal on struct types
                        string precisionPrefix = glslType.StartsWith("struct_") ? "" : "highp ";

                        int storeCount = _outputStoreCount.GetValueOrDefault(param.Index, 1);
                        if (storeCount > 1)
                        {
                            // Multi-store TF: emit N varyings (one per store slot)
                            for (int slot = 0; slot < storeCount; slot++)
                            {
                                string varyingName = $"tf_out_{param.Index}_s{slot}";
                                Builder.AppendLine($"{flatPrefix}out {precisionPrefix}{glslType} {varyingName}; // TF output for param[{param.Index}] slot {slot}/{storeCount}");
                                var varyingInfo = new OutputVaryingInfo(param.Index, outIndex++, varyingName, glslType, storeSlot: slot, storeCount: storeCount);
                                _outputVaryings.Add(varyingInfo);
                                _generatorArgs.OutputVaryings.Add(varyingInfo);
                            }
                        }
                        else
                        {
                            Builder.AppendLine($"{flatPrefix}out {precisionPrefix}{glslType} tf_out_{param.Index}; // TF output for param[{param.Index}]");
                            var varyingInfo = new OutputVaryingInfo(param.Index, outIndex++, $"tf_out_{param.Index}", glslType);
                            _outputVaryings.Add(varyingInfo);
                            _generatorArgs.OutputVaryings.Add(varyingInfo);
                        }
                    }
                }
            }

            EmitStoreAddressVaryings(ref outIndex);
            Builder.AppendLine();
        }

        /// <summary>
        /// Declares, for every output buffer with store sites, one base varying per store group and one stored-mask word
        /// per 32 sites, and points each of the buffer's value varyings at its site's group base, constant and mask bit.
        /// The readback writes a site's value at base + constant, only in vertices whose mask has the site's bit
        /// (Plans/webgl-store-addresses-2026-10-26.md). Before this, every value landed at the vertex's own element
        /// (`buf[k + n] = x` wrote buf[n]) and a store not taken still overwrote it.
        /// </summary>
        private void EmitStoreAddressVaryings(ref int outIndex)
        {
            foreach (var (key, sites) in _storeSites)
            {
                var valueVaryings = _outputVaryings.Where(o => o.ParamIndex == key && !o.IsAtomicVote && !o.IsStoreMeta).ToList();
                if (valueVaryings.Count == 0) continue;
                if (valueVaryings.Count == 1 && !valueVaryings[0].IsEmulated && valueVaryings[0].FieldIndex < 0
                    && valueVaryings[0].StoreCount == 1 && _inputParamIndices.Contains(key) && IsOwnElementCandidate(key))
                {
                    _ownElementOutputs.Add(key);
                    continue;
                }
                // A struct element buffer has one varying per FIELD, not per site: two sites would share them.
                if (sites.Count > 1 && valueVaryings.Any(o => o.FieldIndex >= 0))
                    throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                        feature: $"{sites.Count} store sites into one struct-element buffer in kernel '{Method.Name}'",
                        backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                        remediation: "Store each struct element from one place (build the value, then store once).");
                var bases = new List<string>();
                var baseIndices = new List<int>();
                int groups = sites.Max(s => s.Group) + 1;
                for (int g = 0; g < groups; g++)
                {
                    string name = $"tf_base_{key}_g{g}";
                    Builder.AppendLine($"flat out highp int {name}; // store group {g} base element of output {key} (-1 none, -2 two elements from one site)");
                    var meta = new OutputVaryingInfo(key, outIndex++, name, "int") { IsStoreMeta = true };
                    _outputVaryings.Add(meta);
                    _generatorArgs.OutputVaryings.Add(meta);
                    bases.Add(name);
                    baseIndices.Add(meta.OutputIndex);
                }
                var masks = new List<string>();
                var maskIndices = new List<int>();
                for (int w = 0; w < (sites.Count + 31) / 32; w++)
                {
                    string name = $"tf_mask_{key}_w{w}";
                    Builder.AppendLine($"flat out highp int {name}; // stored-site bits {32 * w}..{32 * w + 31} of output {key}");
                    var meta = new OutputVaryingInfo(key, outIndex++, name, "int") { IsStoreMeta = true };
                    _outputVaryings.Add(meta);
                    _generatorArgs.OutputVaryings.Add(meta);
                    masks.Add(name);
                    maskIndices.Add(meta.OutputIndex);
                }
                _storeBaseVaryings[key] = bases;
                _storeMaskVaryings[key] = masks;
                foreach (var ov in valueVaryings)
                {
                    var site = sites[Math.Max(ov.StoreSlot, 0)];
                    ov.SiteConst = checked((int)site.Const);
                    ov.BaseOutputIndex = baseIndices[site.Group];
                    ov.MaskOutputIndex = maskIndices[site.Slot / 32];
                    ov.MaskBit = 1 << (site.Slot % 32);
                }
            }
        }

        /// <summary>
        /// Emits the address half of a store to output buffer <paramref name="key"/> at site <paramref name="slot"/>,
        /// whose element index is <paramref name="elementIndexExpr"/>: the group base becomes index - constant (or -2
        /// when this vertex already stored a different element there), and the site's mask bit is set.
        /// </summary>
        private void EmitStoreAddress(int key, int slot, string elementIndexExpr, Variable? value)
        {
            if (!_storeSites.TryGetValue(key, out var sites) || slot < 0 || slot >= sites.Count)
                return;
            var site = sites[slot];
            if (_ownElementOutputs.Contains(key))
            {
                if (value != null)
                {
                    AppendLine($"_sv_{key}_{slot} = {StoredShadowValue(key, site, value)};");
                    AppendLine($"_sad_{key}_{slot} = int({elementIndexExpr});");
                    AppendLine($"_ss_{key}_{slot} = ++_sseq;");
                }
                return;
            }
            if (!_storeBaseVaryings.TryGetValue(key, out var bases))
                return;
            // The state lives in locals (`_sa_` + varying name) and every update is copied to the output: reading a
            // vertex shader OUTPUT back is legal GLSL ES, but Chrome's ANGLE (D3D11) did not return the value just
            // written - every first store saw "already stored a different element" (-2).
            string baseVar = bases[site.Group];
            string b = site.Const == 0 ? $"int({elementIndexExpr})" : $"(int({elementIndexExpr}) - ({site.Const}))";
            AppendLine($"_sa_{baseVar} = (_sa_{baseVar} == -1 || _sa_{baseVar} == {b}) ? {b} : -2;");
            AppendLine($"{baseVar} = _sa_{baseVar};");
            string maskVar = _storeMaskVaryings[key][site.Slot / 32];
            string bit = site.Slot % 32 == 31 ? "int(0x80000000u)" : $"{1 << (site.Slot % 32)}";
            AppendLine($"_sa_{maskVar} = _sa_{maskVar} | {bit};");
            AppendLine($"{maskVar} = _sa_{maskVar};");
            if (value != null)
            {
                AppendLine($"_sv_{key}_{slot} = {StoredShadowValue(key, site, value)};");
                AppendLine($"_sad_{key}_{slot} = int({elementIndexExpr});");
                AppendLine($"_ss_{key}_{slot} = ++_sseq;");
            }
        }

        /// <summary>
        /// The value a load of the element just stored must see: the stored value as the buffer holds it (a byte or
        /// short wraps to its width, a Half / BFloat16 / FP8 rounds to its precision), in the site's value type.
        /// </summary>
        private string StoredShadowValue(int key, StoreSite site, Variable value)
        {
            string v = value.Type == site.ValueType ? value.ToString()
                : ForwardConvert(value.ToString(), value.Type, site.ValueType)
                    ?? throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                        feature: $"a {value.Type} value stored into a {site.ValueType} element of output {key} in kernel '{Method.Name}'",
                        backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                        remediation: "Use WebGPU, Wasm or a desktop backend.");
            if (_subWordFloat16Params.Contains(key)) return $"_f16_to_f32(_f32_to_f16({v}))";
            if (_subWordBFloat16Params.Contains(key)) return $"_bf16_to_f32(_f32_to_bf16({v}))";
            if (_subWordFloat8Params.TryGetValue(key, out bool e4m3))
                return e4m3 ? $"_e4m3_to_f32(_f32_to_e4m3({v}))" : $"_e5m2_to_f32(_f32_to_e5m2({v}))";
            if (_subWordParams.TryGetValue(key, out int size) && (site.ValueType == "int" || site.ValueType == "uint"))
            {
                string mask = size == 1 ? "0xFF" : "0xFFFF";
                string sign = size == 1 ? "0x80" : "0x8000";
                string wrapped = _subWordUnsignedParams.Contains(key)
                    ? $"(int({v}) & {mask})"
                    : $"(((int({v}) & {mask}) ^ {sign}) - {sign})";
                return site.ValueType == "int" ? wrapped : $"uint({wrapped})";
            }
            return v;
        }

        /// <summary>A scalar in GLSL type <paramref name="to"/> with the bits (or truth) of <paramref name="from"/>; null for other shapes.</summary>
        private static string? ForwardConvert(string expr, string from, string to)
        {
            if (from == to) return expr;
            return (from, to) switch
            {
                ("float", "int") => $"floatBitsToInt({expr})",
                ("float", "uint") => $"floatBitsToUint({expr})",
                ("int", "float") => $"intBitsToFloat({expr})",
                ("uint", "float") => $"uintBitsToFloat({expr})",
                ("int", "uint") or ("uint", "int") => $"{to}({expr})",
                ("bool", "int") or ("bool", "uint") => $"{to}({expr})",
                ("int", "bool") or ("uint", "bool") => $"(({expr}) != {from}(0))",
                _ => null,
            };
        }

        /// <summary>
        /// Store-to-load forwarding: after a load of element <paramref name="elementIndexExpr"/> of output buffer
        /// <paramref name="key"/> from its texture, takes the value of this thread's most recent store to that element.
        /// Transform feedback only captures stores and the texture keeps the dispatch's input, so a kernel that read
        /// back what it had written (an in-place two-pass transform, `out[i] += x` in a loop) read the old contents
        /// (SpawnDev.Codecs Vp9ForwardWht4x4Gpu.Transform on WebGL: 0 instead of 1600). <paramref name="assign"/>
        /// makes the assignment statement from a shadow expression. A site whose address provably differs from the
        /// load's (both thread-invariant, same signature, other constant) is left out at compile time.
        /// </summary>
        private void EmitStoreForward(Value load, int key, string elementIndexExpr, Value? loadAddress, string targetType, Func<string, string> assign)
        {
            if (!HasStoreSiteState(key) || !_storeSites.TryGetValue(key, out var sites)) return;
            string? signature = null;
            long constant = 0;
            if (loadAddress != null && IsAddressThreadInvariant(loadAddress))
                (signature, constant) = StoreAddressSplit(loadAddress.Resolve());
            var lines = new List<string>();
            foreach (var site in sites)
            {
                // A store that cannot run before this load (no CFG path from it) never forwards to it.
                if (!SiteMayPrecede(site, load)) continue;
                string stamp = $"_ss_{key}_{site.Slot}";
                string cond;
                if (signature != null && site.Invariant && site.BaseSignature == signature)
                {
                    if (site.Const != constant) continue;
                    cond = $"{stamp} > _fb";
                }
                else
                    cond = $"{stamp} > _fb && _sad_{key}_{site.Slot} == int({elementIndexExpr})";
                string shadow = $"_sv_{key}_{site.Slot}";
                if (targetType.Length > 0 && site.ValueType != targetType)
                    shadow = ForwardConvert(shadow, site.ValueType, targetType)
                        ?? throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                            feature: $"a {targetType} load of output {key}, which kernel '{Method.Name}' stores as {site.ValueType}",
                            backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                            remediation: "Load the element as the type it is stored as, or use WebGPU, Wasm or a desktop backend.");
                lines.Add($"if ({cond}) {{ {assign(shadow)} _fb = {stamp}; }}");
            }
            if (lines.Count == 0) return;
            AppendLine("{ int _fb = 0;");
            PushIndent();
            foreach (var l in lines) AppendLine(l);
            PopIndent();
            AppendLine("}");
        }

        /// <summary>
        /// Builds lookup dictionaries from _outputVaryings for O(1) access during code generation.
        /// Must be called after EmitOutputVaryings() populates the list.
        /// </summary>
        private void BuildOutputVaryingIndex()
        {
            _atomicVoteIndex = new Dictionary<int, OutputVaryingInfo>();
            _emulatedIndex = new Dictionary<(int, string), OutputVaryingInfo>();
            _emulatedSlotIndex = new Dictionary<(int, int, string), OutputVaryingInfo>();
            _storeSlotIndex = new Dictionary<(int, int), OutputVaryingInfo>();
            _singleStoreIndex = new Dictionary<int, OutputVaryingInfo>();
            _paramFallbackIndex = new Dictionary<int, OutputVaryingInfo>();

            foreach (var ov in _outputVaryings)
            {
                if (ov.IsAtomicVote)
                    _atomicVoteIndex.TryAdd(ov.ParamIndex, ov);
                if (ov.IsEmulated && ov.EmulatedSuffix != null && ov.StoreSlot >= 0)
                    _emulatedSlotIndex.TryAdd((ov.ParamIndex, ov.StoreSlot, ov.EmulatedSuffix), ov);
                else if (ov.IsEmulated && ov.EmulatedSuffix != null)
                    _emulatedIndex.TryAdd((ov.ParamIndex, ov.EmulatedSuffix), ov);
                if (ov.StoreSlot >= 0 && !ov.IsEmulated)
                    _storeSlotIndex.TryAdd((ov.ParamIndex, ov.StoreSlot), ov);
                if (ov.StoreSlot < 0 && !ov.IsAtomicVote && !ov.IsEmulated && ov.FieldIndex < 0)
                    _singleStoreIndex.TryAdd(ov.ParamIndex, ov);
                _paramFallbackIndex.TryAdd(ov.ParamIndex, ov);
            }
        }

        #endregion

        #region Index Setup

        /// <summary>
        /// The components of an explicitly grouped kernel's Index1D / Index2D / Index3D first parameter (1 / 2 / 3), else 0.
        /// That parameter has no binding of its own (KernelParamOffset 1, the host skips args[0]) but its value is the
        /// launch's first argument: the uniforms <c>u_param0_f{c}</c> (synthetic parameter index 1000 + c), which
        /// WebGLAccelerator sends. It used to be read as <c>_idx</c>, which only an implicitly grouped kernel declares.
        /// </summary>
        private int ExplicitIndexComponents
        {
            get
            {
                if (!EntryPoint.IsExplicitlyGrouped || KernelParamOffset == 0 || EntryPoint.Parameters.Count == 0)
                    return 0;
                var first = EntryPoint.Parameters[0];
                return first == typeof(Index1D) ? 1 : first == typeof(Index2D) ? 2 : first == typeof(Index3D) ? 3 : 0;
            }
        }

        private void SetupIndexVariables()
        {
            // An explicitly grouped kernel's Index argument: the passed value (ExplicitIndexComponents)
            int explicitComponents = ExplicitIndexComponents;
            if (explicitComponents == 1)
                AppendLine("int _idx = u_param0_f0; // the Index1D argument");
            else if (explicitComponents > 1)
            {
                var parts = new System.Collections.Generic.List<string>();
                for (int c = 0; c < explicitComponents; c++) parts.Add($"u_param0_f{c}");
                AppendLine($"ivec{explicitComponents} _idx = ivec{explicitComponents}({string.Join(", ", parts)}); // the Index{explicitComponents}D argument");
            }

            // gl_VertexID provides the flat invocation index
            switch (EntryPoint.IndexType)
            {
                case IndexType.Index1D:
                    AppendLine("int _idx = gl_VertexID;");
                    break;
                case IndexType.Index2D:
                    AppendLine("int _flat_idx = gl_VertexID;");
                    // Need width from a uniform
                    AppendLine("int _idx_x = _flat_idx % u_dimWidth;");
                    AppendLine("int _idx_y = _flat_idx / u_dimWidth;");
                    AppendLine("ivec2 _idx = ivec2(_idx_x, _idx_y);");
                    break;
                case IndexType.Index3D:
                    AppendLine("int _flat_idx = gl_VertexID;");
                    AppendLine("int _idx_x = _flat_idx % u_dimWidth;");
                    AppendLine("int _idx_y = (_flat_idx / u_dimWidth) % u_dimHeight;");
                    AppendLine("int _idx_z = _flat_idx / (u_dimWidth * u_dimHeight);");
                    AppendLine("ivec3 _idx = ivec3(_idx_x, _idx_y, _idx_z);");
                    break;
            }

            // Bind the implicit index parameter (only for auto-grouped kernels, not LoadStreamKernel)
            if (Method.Parameters.Count > 0 && EntryPoint.IndexType != IndexType.None)
            {
                var indexParam = Method.Parameters[0];
                string idxType = EntryPoint.IndexType switch
                {
                    IndexType.Index1D => "int",
                    IndexType.Index2D => "ivec2",
                    IndexType.Index3D => "ivec3",
                    _ => explicitComponents switch { 2 => "ivec2", 3 => "ivec3", _ => "int" }
                };
                var variable = new Variable("_idx", idxType);
                Bind(indexParam, variable);
            }

            // Set gl_Position to dummy value (required for vertex shader)
            AppendLine("gl_Position = vec4(0.0, 0.0, 0.0, 1.0);");
            // Store addresses: nothing stored yet (an unwritten varying is undefined, and the readback must skip it).
            foreach (var bases in _storeBaseVaryings.Values)
                foreach (var b in bases) { AppendLine($"int _sa_{b} = -1;"); AppendLine($"{b} = -1;"); }
            foreach (var masks in _storeMaskVaryings.Values)
                foreach (var m in masks) { AppendLine($"int _sa_{m} = 0;"); AppendLine($"{m} = 0;"); }
            // Own-element outputs start as the element's current value (a thread that does not store writes it back).
            foreach (var key in _ownElementOutputs)
            {
                var ov = _outputVaryings.First(o => o.ParamIndex == key && !o.IsAtomicVote && !o.IsStoreMeta);
                string bn = GetParamBindingName(key);
                string fetch = $"texelFetch({bn}, ivec2((_idx + {bn}_offset) % {bn}_tileW, (_idx + {bn}_offset) / {bn}_tileW), 0).r";
                string samplerType = _bufferGlslTypes.TryGetValue(key, out var bt) ? bt : ov.GlslType ?? "float";
                AppendLine($"{ov.VaryingName} = {ForwardConvert(fetch, samplerType, ov.GlslType ?? "float") ?? fetch};");
            }
            // Store forwarding shadows (EmitStoreForward): each site's last value, element and store stamp.
            if (_storeBaseVaryings.Count > 0 || _ownElementOutputs.Count > 0) AppendLine("int _sseq = 0;");
            foreach (var key in _storeBaseVaryings.Keys.Concat(_ownElementOutputs))
                foreach (var site in _storeSites[key])
                {
                    AppendLine($"{site.ValueType} _sv_{key}_{site.Slot};");
                    AppendLine($"int _sad_{key}_{site.Slot} = -1;");
                    AppendLine($"int _ss_{key}_{site.Slot} = 0;");
                }
            AppendLine("");
        }

        #endregion

        #region Parameter Binding Load

        private void SetupParameterBindings()
        {
            int paramOffset = KernelParamOffset;

            foreach (var param in Method.Parameters)
            {
                if (param.Index < paramOffset) continue;

                // Body struct parameters: each ArrayView field is accessed via the
                // per-field sampler binding (u_param{N}_f{M}). The body-struct value
                // itself is never materialized as a local — GetField on the struct param
                // is intercepted in the standard codegen path (LEA hook in
                // GenerateCode(LoadElementAddress)) and routed by synthetic param index.
                // No-op here.
                if (_bodyStructParamsGL.ContainsKey(param.Index))
                {
                    AppendLine($"// param{param.Index} is body struct (per-field access via u_param{param.Index}_f<N>)");
                    continue;
                }

                var type = param.ParameterType;
                var variable = Load(param);
                IsMultiDim(type, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);
                bool isViewType = isView || type is ViewType;

                if (isViewType)
                {
                    // Buffer parameters: the variable represents the sampler/texture
                    // Actual access is done via texelFetch in LoadElementAddress
                    AppendLine($"// param{param.Index} is buffer (accessed via u_param{param.Index})");
                }
                else if (_emulatedF64Params.Contains(param.Index))
                {
                    Declare(variable);
                    AppendLine($"{variable.Name} = f64_from_ieee754_bits(u_param{param.Index}_lo, u_param{param.Index}_hi);");
                }
                else if (_emulatedI64Params.Contains(param.Index))
                {
                    Declare(variable);
                    AppendLine($"{variable.Name} = uvec2(u_param{param.Index}_lo, u_param{param.Index}_hi);");
                }
                else
                {
                    Declare(variable);
                    AppendLine($"{variable.Name} = u_param{param.Index};");
                }
            }

            AppendLine("");
        }

        #endregion

        #region Hoisted Declarations

        private void EmitHoistedDeclarations()
        {
            foreach (var value in _hoistedPrimitives)
            {
                var variable = Load(value);
                // All LEA / alloca pointers are int indices in GLSL (see EmitLeaIntPointer),
                // regardless of element type. TypeGenerator maps PointerType → element type
                // (e.g. struct_BVHNode for a struct[] alloca), which produced invalid hoists
                // like `struct_N v_K = struct_N(0)` (BVHRayTraversalTest).
                string type;
                string init;
                if (value.Type is PointerType && IsScalarAllocaPointer(value, out var scalarElemType))
                {
                    // Scalar alloca (e.g. a local `ulong` later passed `ref` into a real,
                    // non-inlined fn-def call - see GenerateCode(Alloca)'s matching "Scalar
                    // alloca" branch). Its GLSL representation IS its pointee's own type
                    // (uvec2 for an emulated ulong), not the "int index" convention that's
                    // correct for LEA/array-alloca pointers. Discovered 2026-09-22: hoisting
                    // this as "int" - the pre-fn-def-codegen default, when every PointerType
                    // hoist really was an int-indexed buffer/array pointer - produced "cannot
                    // convert from highp 2-component vector of uint to highp int" once
                    // Blake2b's mixing function (4 ref ulong params) started routing through
                    // the fn-def path instead of being fully inlined.
                    type = scalarElemType!;
                    // a local struct variable needs every field in its constructor: `struct_N(0)` does not compile
                    // ("Number of constructor parameters does not match the number of structure fields", FLAC 2026-10-26)
                    init = value is Alloca structAlloca && structAlloca.AllocaType is global::ILGPU.IR.Types.StructureType allocaStruct
                        ? GetStructDefaultInitializer(allocaStruct)
                        : GetDefaultValue(type);
                    if (IsLocalStructAlloca(value))
                        _localStructVariables.Add(variable.Name);
                }
                else if (value.Type is PointerType)
                {
                    type = "int";
                    init = "0";
                }
                else if (value.Type is global::ILGPU.IR.Types.StructureType structType
                    && TypeGenerator[value.Type].StartsWith("struct_"))
                {
                    type = TypeGenerator[value.Type];
                    init = GetStructDefaultInitializer(structType);
                }
                else
                {
                    type = TypeGenerator[value.Type];
                    init = GetDefaultValue(type);
                }
                TryEmitDeclaration(variable.Name, type, init, initializerIsDefault: true);
            }
        }

        /// <summary>
        /// True when <paramref name="value"/> is a SCALAR alloca (a local variable that was
        /// address-taken - e.g. later passed `ref`/`out` into a real, non-inlined fn-def call -
        /// not a `LocalMemory`/`new T[N]` array). Mirrors the exact classification
        /// <see cref="GenerateCode(Alloca)"/> uses for its own "Scalar alloca" branch, so a
        /// value hoisted for cross-block visibility gets the SAME declared type it would have
        /// gotten had it first been visited during body codegen instead. Array allocas and
        /// LEA-derived buffer pointers are unaffected - they still hoist as the "int index"
        /// pointer convention this backend uses for them (<paramref name="scalarElemType"/> is
        /// null for those, and the caller keeps its existing int/0 fallback).
        /// </summary>
        private bool IsScalarAllocaPointer(Value value, out string? scalarElemType)
        {
            scalarElemType = null;
            if (value is not Alloca alloca) return false;
            if (alloca.IsArrayAllocation(out _)) return false;
            foreach (var use in alloca.Uses)
            {
                if (use.Resolve() is NewView) return false; // scalarized user array - stays "int"
            }
            scalarElemType = TypeGenerator[alloca.AllocaType];
            return true;
        }

        private string GetDefaultValue(string glslType) => glslType switch
        {
            "bool" => "false",
            "int" => "0",
            "uint" => "0u",
            "float" => "0.0",
            "vec2" => "vec2(0.0)",
            "vec3" => "vec3(0.0)",
            "vec4" => "vec4(0.0)",
            "emu_f64i" => "emu_f64i(0u, 0u)",
            "ivec2" => "ivec2(0)",
            "ivec3" => "ivec3(0)",
            "uvec2" => "uvec2(0u)",
            _ => $"{glslType}(0)"
        };

        private void EmitHoistedOrTypedAssignment(Value value, Variable target, string valueExpr, string comment = "")
        {
            if (_hoistedPrimitives.Contains(value))
                AppendLine($"{target} = {valueExpr};{(string.IsNullOrEmpty(comment) ? "" : $" // {comment}")}");
            else
                EmitTypedAssignment(target, TypeGenerator[value.Type], valueExpr, comment);
        }

        /// <summary>
        /// Override Alloca to declare local arrays at function scope (not inside switch/case).
        /// In multi-block kernels, arrays must be visible across all state machine blocks.
        /// </summary>
        public override void GenerateCode(Alloca value)
        {
            NoteSharedAllocation(value);
            if (value.IsArrayAllocation(out var lengthVal))
            {
                int arraySize = lengthVal.Int32Value;
                string elementType = TypeGenerator[value.AllocaType];
                string arrayName = $"local_arr_{_localArrayCounter++}";
                var target = Load(value);
                _allocaArrayNames[target.Name] = arrayName;
                bool firstPtrDecl = declaredVariables.Add(target.Name);
                // Use VariableBuilder when state machine is active to hoist to function scope
                if (HoistDeclarations)
                {
                    VariableBuilder.AppendLine($"    {elementType} {arrayName}[{arraySize}];");
                    // Declare the alloca's pointer variable as offset=0 so downstream
                    // "generic LEA" codegen that emits `v_target = v_alloca + offset`
                    // compiles cleanly. Without this, LocalMemory<int>(>=32) kernels
                    // that survive SSAStructureConstruction (per its length threshold)
                    // hit "undeclared identifier" on the alloca's pointer variable.
                    // Tuvok 2026-04-24 VP9 iDCT 8x8 WebGL path.
                    if (firstPtrDecl)
                        VariableBuilder.AppendLine($"    int {target.Name} = 0;");
                }
                else
                {
                    AppendLine($"{elementType} {arrayName}[{arraySize}];");
                    if (firstPtrDecl)
                        AppendLine($"int {target.Name} = 0;");
                }
                return;
            }

            // Scalarized-array case: ILGPU IR can optimize `LocalMemory.Allocate<T>(1)`
            // so neither IsArrayAllocation nor IsSimpleAllocation reflects the
            // user-array intent (ArrayLength gets simplified). The signal that
            // distinguishes "user-array, scalarized" from "compiler-scratch scalar"
            // is whether the alloca has a NewView consumer - LocalMemory returns
            // an ArrayView through NewView; compiler-generated scratch doesn't.
            // Treat the user-array case as a 1-element array so downstream
            // NewView + LEA + Store/Load preserve array semantics. Without this,
            // the GLSL emits `int v_X;` (scalar), NewView fallback emits a
            // comment-only alias for v_Y, and downstream `v_Y + offset` is
            // an undeclared identifier. Fixes WebGLTests.NoHelperOutLikeAllocaTest.
            bool hasNewViewConsumer = false;
            foreach (var use in value.Uses)
            {
                if (use.Resolve() is global::ILGPU.IR.Values.NewView)
                {
                    hasNewViewConsumer = true;
                    break;
                }
            }
            if (hasNewViewConsumer)
            {
                string elementType = TypeGenerator[value.AllocaType];
                string arrayName = $"local_arr_{_localArrayCounter++}";
                var target = Load(value);
                _allocaArrayNames[target.Name] = arrayName;
                bool firstPtrDecl = declaredVariables.Add(target.Name);
                if (HoistDeclarations)
                {
                    VariableBuilder.AppendLine($"    {elementType} {arrayName}[1];");
                    if (firstPtrDecl)
                        VariableBuilder.AppendLine($"    int {target.Name} = 0;");
                }
                else
                {
                    AppendLine($"{elementType} {arrayName}[1];");
                    if (firstPtrDecl)
                        AppendLine($"int {target.Name} = 0;");
                }
                return;
            }

            // Scalar alloca (e.g. `out int sum` lowering to a single int slot).
            // Without this declaration, downstream code that writes through the
            // alloca's variable name (e.g. `v_2 = v_1;` for the implicit zero
            // init, or `v_15 = v_2;` for a load-back after a fn-def helper
            // wrote through its inout param) hits "undeclared identifier".
            // The base WGSL backend pre-declares scalar allocas via
            // SetupAllocations + GenerateCodeInternal, but the GLSL kernel
            // path uses GenerateKernelBody which skips that setup; we declare
            // the slot here on first visit instead.
            {
                string elementType = TypeGenerator[value.AllocaType];
                var target = Load(value);
                if (declaredVariables.Add(target.Name))
                {
                    if (HoistDeclarations)
                        VariableBuilder.AppendLine($"    {elementType} {target.Name};");
                    else
                        AppendLine($"{elementType} {target.Name};");
                }
            }
        }

        /// <summary>
        /// Override NewArray to declare local arrays at function scope (not inside switch/case).
        /// NewArray is the IR value for inline array initializations like BVHNode[] nodes = [...].
        /// </summary>
        public override void GenerateCode(global::ILGPU.IR.Values.NewArray value)
        {
            var arrayType = value.Type;
            string elementType = TypeGenerator[arrayType.ElementType];
            int arraySize = 1;
            foreach (var dim in value.Nodes)
            {
                if (dim.Resolve() is PrimitiveValue pv)
                    arraySize *= pv.Int32Value;
            }
            string arrayName = $"local_arr_{_localArrayCounter++}";
            var target = Load(value);
            _allocaArrayNames[target.Name] = arrayName;
            bool firstPtrDecl = declaredVariables.Add(target.Name);
            if (HoistDeclarations)
            {
                VariableBuilder.AppendLine($"    {elementType} {arrayName}[{arraySize}];");
                if (firstPtrDecl)
                    VariableBuilder.AppendLine($"    int {target.Name} = 0;");
            }
            else
            {
                AppendLine($"{elementType} {arrayName}[{arraySize}];");
                if (firstPtrDecl)
                    AppendLine($"int {target.Name} = 0;");
            }
        }

        #endregion

        #region Kernel Body Generation

        private void GenerateKernelBody()
        {
            if (Method.Blocks.Count == 1)
            {
                GenerateBlockCode(Method.Blocks.First());
                return;
            }

            // Always use structured code gen — the state machine (switch/case
            // inside a loop) triggers ANGLE D3D11 "Error compiling dynamic
            // vertex executable" when Transform Feedback is active.
            _visitedBlocks.Clear();
            _activeLoopHeaders.Clear();
            // Declarations made while emitting (Declare, DeclarationPrefix) go to function scope, spliced in here.
            HoistDeclarations = true;
            VariableBuilder.Clear();
            int declarationsAt = Builder.Length;
            GenerateStructuredCode(Method.EntryBlock, null);
            HoistDeclarations = false;
            if (VariableBuilder.Length > 0)
                Builder.Insert(declarationsAt, VariableBuilder.ToString());
        }

        /// <summary>
        /// Propagates the kernel's buffer-pointer mappings (_leaParamMap, _crossBlockPointerExprs)
        /// through each phi copy - without this, multi-block kernels lose their buffer pointer
        /// mappings after phi resolution and Stores miss their TF outputs.
        /// </summary>
        protected override void OnPhiCopied(Variable target, Variable source)
        {
            if (_leaParamMap.TryGetValue(source.Name, out var phiParamIdx))
                _leaParamMap[target.Name] = phiParamIdx;
            if (_crossBlockPointerExprs.TryGetValue(source.Name, out var phiExpr))
                _crossBlockPointerExprs[target.Name] = phiExpr;
        }

        #endregion

        #region Overrides for Kernel-Specific Code Gen

        public override void GenerateCode(global::ILGPU.IR.Values.Parameter parameter) { }

        public override void GenerateCode(global::ILGPU.IR.Values.AddressSpaceCast value)
        {
            // GLSL has no pointer types - both ref/out params and direct
            // memory accesses lower through the same int variable. Cross-
            // address-space casts (e.g. local alloca -> function param) are
            // therefore a no-op at the GLSL level: alias the cast result to
            // the source variable so downstream code (notably fn-def calls
            // with `inout int` ref params) sees the original alloca and the
            // helper's writes propagate back via inout semantics. Without
            // this aliasing the cast emitted `int v_X; v_X = v_Y;` which
            // copied the value at the call site - the helper then wrote to
            // a temporary and the caller never observed the result.
            var source = Load(value.Value);
            valueVariables[value] = source;
        }

        public override void GenerateCode(ReturnTerminator value)
        {
            // Kernel: just return from main()
            AppendLine("return;");
        }

        /// <summary>
        /// Emits 0 to every atomic vote TF varying at the start of main() so that
        /// threads taking an early-return path contribute nothing to the accumulated sum.
        /// Must be called after EmitOutputVaryings() populates _outputVaryings.
        /// </summary>
        private void InitializeAtomicVoteVaryings()
        {
            foreach (var varying in _outputVaryings)
            {
                if (varying.IsAtomicVote)
                    AppendLine($"{varying.VaryingName} = {varying.GlslType}(0); // atomic vote default: no contribution");
            }
        }

        /// <summary>
        /// Emulates Atomic.Add in WebGL2 vertex shaders using the "vote" TF pattern:
        /// each thread emits its increment to a TF varying; JS sums all per-vertex
        /// contributions and adds the total to buffer[element] after the draw.
        ///
        /// Limitations:
        /// - The return value (old value before add) is approximated as 0. Kernels
        ///   that use Atomic.Add as a compaction slot allocator (e.g. DepthToGaussianKernel)
        ///   cannot be correctly emulated in WebGL2 — use the ILGPU 2D-dispatch fix instead.
        /// - Only Add is handled; other atomic kinds fall back to the base no-op.
        /// </summary>
        public override void GenerateCode(GenericAtomic value)
        {
            // WebGL only supports Atomic.Add via the vote TF varying workaround.
            // All other atomic operations (And, Or, Xor, Min, Max, Exchange) are
            // unsupported and MUST throw - silent zeros produce wrong results.
            if (value.Kind != AtomicKind.Add)
            {
                throw new NotSupportedException(
                    $"Atomic.{value.Kind} is not supported on the WebGL backend. " +
                    $"Only Atomic.Add has partial support (via Transform Feedback vote pattern). " +
                    $"Use WebGPU, Wasm, or a desktop backend for kernels that require {value.Kind} atomics.");
            }

            var target = Load(value);
            var address = Load(value.Target);
            var atomicVal = Load(value.Value);

            // The vote is right only when ALL of these hold; anything else threw nothing and gave a silent wrong answer
            // (AtomicIntBuffer_AppendSlotAndPlainStore_MatchesOracle, 2026-11-01: `slot = Atomic.Add(ref buf[0], 1);
            // buf[1 + slot] = i` on an ArrayView1D read back counter = 0):
            //  - the old value is unused: the vote cannot produce it, and every thread got 0 (a slot allocator then
            //    writes every item to the same slot);
            //  - the target param got a vote varying: only atomic-only params get one, so a buffer the kernel ALSO stores
            //    to dropped the add entirely;
            //  - the element is 32-bit integer: glWorker.js sums the votes as Int32 (float bits summed as ints are garbage);
            //  - the target is element 0 of the view: glWorker.js adds the sum to the view's FIRST element (writeByteOffset
            //    = the view's start), so `Atomic.Add(ref hist[bin], 1)` piled every bin into bin 0.
            OutputVaryingInfo? atomicVarying = null;
            string? why = null;
            if (value.Uses.HasAny)
                why = "the old value Atomic.Add returns is used (WebGL can only sum increments after the draw)";
            else if (!_leaParamMap.TryGetValue(address.ToString(), out var paramIdx)
                || !_atomicVoteIndex!.TryGetValue(paramIdx, out atomicVarying) || atomicVarying == null)
                why = "the buffer is also written with plain stores (or could not be resolved to a kernel parameter)";
            else if (atomicVarying.GlslType is not ("int" or "uint"))
                why = $"the element type is {atomicVarying.GlslType} (the emulation sums 32-bit integers)";
            else if (!IsElementZeroOfView(value.Target))
                why = "the target element is not element 0 of the view (the emulation adds every thread's increment to element 0)";
            if (why != null)
                throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                    feature: "Atomic.Add",
                    backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                    remediation: $"WebGL2 has no atomics; Atomic.Add is emulated only as a sum of 32-bit integer increments into element 0 " +
                        $"of a buffer the kernel does not otherwise write, with the result unused. Here {why}. Use WebGPU, Wasm, or a " +
                        "desktop backend; consumers can declare RequiresAtomics = true on AcceleratorRequirements to filter WebGL at selection time.");

            if (!_hoistedPrimitives.Contains(value))
                Declare(target);
            AppendLine($"{target} = {target.Type}(0); // atomic return (unused; WebGL2 Add vote emulation)");

            // Emit the increment to the atomic vote TF varying so JS can accumulate it
            string castVal = CastIfNeeded(atomicVal, atomicVarying!.GlslType ?? "int");
            AppendLine($"{atomicVarying.VaryingName} = {castVal}; // atomic vote emit");
        }

        /// <summary>True when <paramref name="ptr"/> addresses element 0 of its view: the view's own pointer, or an element address at constant 0.</summary>
        private static bool IsElementZeroOfView(Value ptr)
        {
            var v = ptr.Resolve();
            while (v is AddressSpaceCast cast) v = cast.Value.Resolve();
            if (v is not LoadElementAddress lea) return true;
            var offset = lea.Offset.Resolve();
            while (offset is ConvertValue cv) offset = cv.Value.Resolve();
            return offset is PrimitiveValue pv && pv.RawValue == 0;
        }

        /// <summary>
        /// Cross-assembly struct accessors (e.g. SpawnDev.ILGPU.ML.Tensors.TensorView.Get2D)
        /// compile to <see cref="MethodCall"/> nodes when the kernel lambda lives in a
        /// different assembly. <see cref="GLSLFunctionGenerator"/> cannot route buffer
        /// access for body-struct fields (no <see cref="TryResolveBodyStructField"/>), so
        /// fn-call emission silently zeros. Inline single-block implementations at the
        /// kernel call site by binding callee parameters to the caller's variables -
        /// same pattern as <see cref="global::SpawnDev.ILGPU.WebGPU.Backend.WGSLKernelFunctionGenerator.GenerateCode(MethodCall)"/>.
        /// </summary>
        public override void GenerateCode(MethodCall methodCall)
        {
            var targetMethod = methodCall.Target;

            if (targetMethod.HasImplementation
                && !targetMethod.HasFlags(MethodFlags.External)
                && !targetMethod.HasFlags(MethodFlags.Intrinsic)
                && targetMethod.HasFlags(MethodFlags.Inline))
            {
                var blockList = targetMethod.Blocks.ToList();
                if (blockList.Count == 1)
                {
                    InlineCrossAssemblyMethodCall(methodCall, targetMethod, blockList[0]);
                    return;
                }
            }

            // Packed-4-bit view forwarded to a [NoInlining] helper: GLSL ES 3.0 has no pointer
            // types, so the view param is passed as a sampler TRIPLE (isampler2D + tileW + offset).
            // Expand each such arg at the call site to the kernel's global uniforms; the matching
            // helper signature (GLSLFunctionGenerator.GenerateHeaderStub) accepts the triple.
            if (TryEmitPackedViewHelperCall(methodCall, targetMethod))
                return;

            base.GenerateCode(methodCall);
        }

        /// <summary>
        /// Emits a call to a helper fn that takes one or more packed-4-bit view params, expanding
        /// each packed-view arg into the sampler triple (u_param{N}, u_param{N}_tileW,
        /// u_param{N}_offset). Returns false (no emission) when the target has no packed-view params,
        /// so the caller falls through to the standard path.
        /// </summary>
        private bool TryEmitPackedViewHelperCall(MethodCall methodCall, Method targetMethod)
        {
            // Fast reject: does this target have ANY packed-view param recorded?
            bool any = false;
            for (int i = 0; i < targetMethod.Parameters.Count; i++)
            {
                if (_generatorArgs.HelperPackedViewParams.ContainsKey((targetMethod.Id, targetMethod.Parameters[i].Index)))
                { any = true; break; }
            }
            if (!any) return false;

            Variable? target = null;
            if (!methodCall.Type.IsVoidType)
            {
                target = Load(methodCall);
                Declare(target);
            }

            var args = new StringBuilder();
            bool first = true;
            for (int i = 0; i < methodCall.Count && i < targetMethod.Parameters.Count; i++)
            {
                var calleeParam = targetMethod.Parameters[i];
                if (_generatorArgs.HelperPackedViewParams.ContainsKey((targetMethod.Id, calleeParam.Index)))
                {
                    // Resolve the kernel param backing this view arg to get its binding name.
                    var arg = methodCall[i].Resolve();
                    var kp = ResolveToParameter(arg) as global::ILGPU.IR.Values.Parameter;
                    if (kp == null)
                        return false; // can't resolve - bail to standard path (would be wrong anyway)
                    string bn = GetParamBindingName(kp.Index);
                    if (!first) args.Append(", ");
                    first = false;
                    args.Append($"{bn}, {bn}_tileW, {bn}_offset");
                }
                else
                {
                    if (!first) args.Append(", ");
                    first = false;
                    args.Append(Load(methodCall[i]));
                }
            }

            string fn = GLSLFunctionGenerator.GetMethodName(targetMethod);
            if (methodCall.Type.IsVoidType)
                AppendLine($"{fn}({args});");
            else
                AppendLine($"{target} = {fn}({args});");
            return true;
        }

        private void InlineCrossAssemblyMethodCall(
            MethodCall methodCall,
            Method targetMethod,
            BasicBlock block)
        {
            var savedParamBindings = new List<(Value Param, Variable? Previous)>();

            _inlineParamAliasesGL.Clear();
            for (int i = 0; i < targetMethod.Parameters.Count && i < methodCall.Nodes.Length; i++)
            {
                var param = targetMethod.Parameters[i];
                var arg = methodCall.Nodes[i].Resolve();
                if (param is global::ILGPU.IR.Values.Parameter hp)
                    _inlineParamAliasesGL[hp] = arg;

                valueVariables.TryGetValue(param, out var previous);
                savedParamBindings.Add((param, previous));
                valueVariables[param] = Load(arg);
            }

            Variable? resultVar = null;
            if (!methodCall.Type.IsVoidType)
            {
                resultVar = Load(methodCall);
                Declare(resultVar);
            }

            foreach (var value in block)
                GenerateCodeFor(value);

            if (block.Terminator is ReturnTerminator ret
                && resultVar != null
                && !ret.IsVoidReturn)
            {
                AppendLine($"{resultVar} = {Load(ret.ReturnValue.Resolve())};");
            }

            foreach (var (param, previous) in savedParamBindings)
            {
                if (previous != null)
                    valueVariables[param] = previous;
                else
                    valueVariables.Remove(param);
            }

            _inlineParamAliasesGL.Clear();
        }

        public override void GenerateCode(LoadElementAddress value)
        {
            var target = Load(value);
            var offset = Load(value.Offset);

            // SubView chain walk: an in-kernel sub-view (`view.SubView(o, n)`) has no GLSL variable of its own - its
            // offset is added here, at the element address, and the address continues with the view it was cut from
            // (every path below resolves THROUGH sub-views to their parameter). The offset used to be dropped:
            // `input.SubView(4, 8)[i]` read input[i] (silent wrong values; SubViewLoad_InKernelOffset_ReadsTheOffsetElements).
            string offsetExpr = offset.ToString();
            var effectiveSource = StripAlignmentHints(value.Source);
            while (effectiveSource is SubViewValue sv)
            {
                var svOffset = Load(sv.Offset);
                bool svOffsetIsEmuI64 = Backend.EnableI64Emulation
                    && sv.Offset.Resolve().BasicValueType == BasicValueType.Int64;
                string svOffsetExpr = svOffsetIsEmuI64 ? $"i64_to_i32({svOffset})" : $"int({svOffset})";
                offsetExpr = $"(({svOffsetExpr}) + int({offsetExpr}))";
                effectiveSource = StripAlignmentHints(sv.Source);
            }

            // Body-struct view-field LEA: when LEA's source resolves (possibly through
            // an ArrayView1D wrapper's nested GetField extracting BaseView) to
            // GetField(bodyStructParam, viewFieldIdx), route to the per-field synthetic
            // param index. Walks chained GetFields to handle both raw ArrayView<T> body
            // fields (one GetField step) and ArrayView1D<T,Stride> body fields (two
            // GetField steps: outer extracts wrapper, inner extracts BaseView).
            if (TryResolveBodyStructField(effectiveSource,
                    out var bsParamIdx, out var bsFieldIdx, out var bsViewInfo))
            {
                int synth = bsViewInfo.SyntheticParamIndex;
                string bindingName = bsViewInfo.BindingName;

                if (_crossBlockPointers.Contains(value) && !_structFieldCounts.ContainsKey(synth))
                {
                    _crossBlockPointerExprs[target.Name] = $"texelFetch({bindingName}, ivec2((int({offsetExpr}) + {bindingName}_offset) % {bindingName}_tileW, (int({offsetExpr}) + {bindingName}_offset) / {bindingName}_tileW), 0)";
                    _crossBlockIndexExprs[target.Name] = offsetExpr;
                }

                EmitLeaIntPointer(target, offsetExpr, $"body-struct LEA into {bindingName}");
                Bind(value, new Variable(target.Name, "int"));
                _leaParamMap[target.Name] = synth;
                if (_subWordParams.ContainsKey(synth))
                    _subWordLEAVars[target.Name] = synth;
                return;
            }

            if (ResolveToParameter(effectiveSource) is global::ILGPU.IR.Values.Parameter param)
            {
                int paramOffset = KernelParamOffset;
                if (param.Index >= paramOffset)
                {
                    // Buffer access via texelFetch from sampler2D
                    if (_emulatedF64Params.Contains(param.Index) || _emulatedI64Params.Contains(param.Index))
                    {
                        bool isF64 = _emulatedF64Params.Contains(param.Index);
                        _emulatedVarMappings[target.Name] = (param.Index, isF64);

                        AppendLine($"int {target.Name}_base_idx = int({offsetExpr}) * 2;");
                        return;
                    }

                    // A struct element is read texel by texel through its index variable (hoisted), here and in another block.
                    if (_crossBlockPointers.Contains(value) && !_structFieldCounts.ContainsKey(param.Index))
                    {
                        string cbBn = GetParamBindingName(param.Index);
                        _crossBlockPointerExprs[target.Name] = $"texelFetch({cbBn}, ivec2((int({offsetExpr}) + {cbBn}_offset) % {cbBn}_tileW, (int({offsetExpr}) + {cbBn}_offset) / {cbBn}_tileW), 0)";
                        _crossBlockIndexExprs[target.Name] = offsetExpr;
                    }

                    EmitLeaIntPointer(target, offsetExpr, $"LEA into param{param.Index}");
                    // Re-bind with correct type: the GLSL variable is declared as 'int',
                    // but the IR type is a pointer whose element type may differ (e.g. float).
                    Bind(value, new Variable(target.Name, "int"));
                    // Store the param index for Load/Store to use
                    _leaParamMap[target.Name] = param.Index;
                    // Track sub-word LEA for Load extraction
                    if (_subWordParams.ContainsKey(param.Index))
                        _subWordLEAVars[target.Name] = param.Index;
                    return;
                }
            }

            // Fallback: check if the source variable is already in _leaParamMap
            // This happens for 2D/3D views where GetField(viewParam, 0) creates a buffer
            // alias that is in _leaParamMap, but ResolveToParameter can't trace through
            // the StructureType → GetField → ViewType chain
            var sourceVal = Load(effectiveSource);
            if (_leaParamMap.TryGetValue(sourceVal.ToString(), out var sourceParamIdx))
            {
                if (_crossBlockPointers.Contains(value) && !_structFieldCounts.ContainsKey(sourceParamIdx))
                {
                    string srcBn = GetParamBindingName(sourceParamIdx);
                    _crossBlockPointerExprs[target.Name] = $"texelFetch({srcBn}, ivec2((int({offsetExpr}) + {srcBn}_offset) % {srcBn}_tileW, (int({offsetExpr}) + {srcBn}_offset) / {srcBn}_tileW), 0)";
                    _crossBlockIndexExprs[target.Name] = offsetExpr;
                }

                EmitLeaIntPointer(target, offsetExpr, $"LEA into param{sourceParamIdx} (via alias)");
                Bind(value, new Variable(target.Name, "int"));
                _leaParamMap[target.Name] = sourceParamIdx;
                if (_subWordParams.ContainsKey(sourceParamIdx))
                    _subWordLEAVars[target.Name] = sourceParamIdx;
                return;
            }

            // Local-alloca LEA: when source is an array alloca we declared as
            // `local_arr_N[size]` with accompanying `int v_source = 0;`, register
            // `_leaArrayExprs[target] = "local_arr_N[offset]"` so downstream Store/Load
            // emit `local_arr_N[offset] = val;` / `val = local_arr_N[offset];` instead
            // of the generic-LEA integer-sum pattern that gets overwritten by Store's
            // fallback branch. Without this hand-off, stores go to the LEA scalar
            // itself (`v_target = val`) and disappear, producing silent-wrong-output.
            // Tuvok 2026-04-24 VP9 iDCT 8x8 WebGL, final data-correctness layer.
            if (_allocaArrayNames.TryGetValue(sourceVal.Name, out var localArrName))
            {
                Declare(target);
                AppendLine($"{target} = {sourceVal} + {offsetExpr}; // LEA into {localArrName}");
                _leaArrayExprs[target.Name] = $"{localArrName}[{offsetExpr}]";
                return;
            }

            Declare(target);
            AppendLine($"{target} = {sourceVal} + {offsetExpr}; // generic LEA");
        }

        /// <summary>
        /// The declaration prefix ("type ") for a value's assignment, or "" when it is hoisted or its name is already
        /// declared. A helper inlined at several call sites emits its IR values under the same names each time: the
        /// arithmetic emitters declared them again ("'v_1224' : redefinition"; SpawnDev.Codecs Av1ForwardDct16/32,
        /// Av1ForwardAdst16, Av1InverseAdst16, Vp9ForwardDct32x32 on WebGL). In a multi-block body the first declaration
        /// goes to function scope (<see cref="GLSLCodeGenerator.VariableBuilder"/>): declared where it was first emitted,
        /// inside a branch or loop body, a later copy in another scope read it undeclared ("'v_5761' : undeclared
        /// identifier", Vp9ForwardDct32x32).
        /// </summary>
        private string DeclarationPrefix(Value value, Variable target, string typedPrefix)
        {
            if (_hoistedPrimitives.Contains(value)) return "";
            if (!declaredVariables.Add(target.Name)) return "";
            if (!HoistDeclarations) return typedPrefix;
            if (typedPrefix.Trim() == "bool") booleanVariables.Add(target.Name);
            VariableBuilder.AppendLine($"    {typedPrefix}{target.Name};");
            return "";
        }

        private readonly Dictionary<string, int> _leaParamMap = new();
        /// <summary>Cross-block pointer name -> its element index expression (for <see cref="EmitStoreForward"/>).</summary>
        private readonly Dictionary<string, string> _crossBlockIndexExprs = new();
        /// <summary>Maps parameter index → GLSL element type ("int", "uint", "float") for buffer params.</summary>
        private readonly Dictionary<int, string> _bufferGlslTypes = new();

        /// <summary>
        /// GLSL expression reading one leaf field of element <paramref name="elemIdx"/> of a struct buffer
        /// bound as <paramref name="bn"/>. The texture is the element array's raw bytes, one 32-bit texel per 4
        /// bytes, so the leaf lives at byte (index + offset) * elementSize + leaf.ByteOffset (ILGPU's real
        /// layout, padding included); a 64-bit emulated leaf is TWO texels; a byte/short leaf is shifted and
        /// masked out of its texel, zero-extended. Shared by the whole-element load and the single-field load
        /// through a <see cref="LoadFieldAddress"/> so the two can never disagree.
        /// </summary>
        private static string StructLeafFetchExpr(StructLeaf leaf, string elemIdx, string bn, int elemSize)
        {
            string Fetch(string texelIdx) =>
                $"texelFetch({bn}, ivec2(({texelIdx}) % {bn}_tileW, ({texelIdx}) / {bn}_tileW), 0).r";
            if (leaf.ByteSize < 4)
            {
                // byte / short: shift + mask out of its texel, zero-extended (the backend's sub-word register
                // convention; a signed use re-extends at its widening convert). A struct of only sub-word fields
                // can have a size that is not a multiple of 4, so the texel and shift are computed per element.
                if (leaf.Basic != BasicValueType.Int8 && leaf.Basic != BasicValueType.Int16)
                    throw new NotSupportedException(
                        $"WebGL: struct buffer field {leaf.Path} ({leaf.Basic}, {leaf.ByteSize} bytes) cannot be read - " +
                        "16/8-bit float fields (Half, BFloat16, FP8) inside a struct buffer are not supported. " +
                        "Widen the field to float.");
                string texelIdx, shift;
                if (elemSize % 4 == 0)
                {
                    texelIdx = $"(int({elemIdx}) + {bn}_offset) * {elemSize / 4} + {leaf.ByteOffset / 4}";
                    shift = $"{(leaf.ByteOffset % 4) * 8}u";
                }
                else
                {
                    string byteAddr = $"((int({elemIdx}) + {bn}_offset) * {elemSize} + {leaf.ByteOffset})";
                    texelIdx = $"({byteAddr} >> 2)";
                    shift = $"uint(({byteAddr} & 3) * 8)";
                }
                string raw = $"((uint({Fetch(texelIdx)}) >> {shift}) & {(1u << (leaf.ByteSize * 8)) - 1u}u)";
                return $"int({raw})";
            }
            if (elemSize % 4 != 0 || leaf.ByteOffset % 4 != 0 || leaf.ByteSize != 4 && leaf.ByteSize != 8)
                throw new NotSupportedException(
                    $"WebGL: reading struct field {leaf.Path} ({leaf.ByteSize} bytes at byte {leaf.ByteOffset} of a " +
                    $"{elemSize}-byte element) from a buffer is not supported. Use WebGPU/Wasm.");
            string texel0 = $"(int({elemIdx}) + {bn}_offset) * {elemSize / 4} + {leaf.ByteOffset / 4}";
            if (leaf.IsEmulated64)
            {
                string lo = $"uint({Fetch(texel0)})";
                string hi = $"uint({Fetch(texel0 + " + 1")})";
                return leaf.IsF64 ? $"f64_from_ieee754_bits({lo}, {hi})" : $"uvec2({lo}, {hi})";
            }
            if (leaf.GlslType == "float") return $"intBitsToFloat({Fetch(texel0)})";
            if (leaf.GlslType == "uint") return $"uint({Fetch(texel0)})";
            return Fetch(texel0);
        }

        /// <summary>
        /// Field addresses INTO a struct buffer element: LFA target name -> (buffer param index, the element
        /// LEA's index variable, first flattened leaf, leaf count). A Load through one reads just those
        /// leaves; see <see cref="GenerateCode(LoadFieldAddress)"/>.
        /// </summary>
        private readonly Dictionary<string, (int ParamIdx, string ElemIdx, int FirstLeaf, int LeafCount)> _lfaBufferFields = new();

        /// <summary>
        /// A field address into a struct-buffer element (<c>pairs[i].Key</c>). The base generator only emitted
        /// a comment here, and a Load through the result read an UNINITIALIZED local: every
        /// <c>keys[i] = pairs[i].Key</c> on WebGL produced 0 (4099 of 4099,
        /// SimdAddressShapes_NonUnitStrideAccesses_Exact, 2026-09-28) while whole-element loads were right.
        /// Now the address is recorded and the Load fetches exactly the field's texels.
        /// </summary>
        public override void GenerateCode(LoadFieldAddress value)
        {
            base.GenerateCode(value);
            var source = Load(value.Source);
            if (_leaParamMap.TryGetValue(source.ToString(), out var paramIdx)
                && _structFieldCounts.TryGetValue(paramIdx, out var fieldCount) && fieldCount > 0)
            {
                var target = Load(value);
                _lfaBufferFields[target.ToString()] = (paramIdx, source.ToString(), value.FieldSpan.Index, value.FieldSpan.Span);
            }
        }

        public override void GenerateCode(global::ILGPU.IR.Values.Load loadVal)
        {
            var target = Load(loadVal);
            var source = Load(loadVal.Source);

            // Local array element access via LAEA pointer
            if (_leaArrayExprs.TryGetValue(source.Name, out var arrayExpr))
            {
                if (_hoistedPrimitives.Contains(loadVal))
                    AppendLine($"{target} = {arrayExpr};");
                else
                    EmitTypedAssignment(target, TypeGenerator[loadVal.Type], arrayExpr);
                return;
            }

            // Load of one field (or a nested sub-struct) of a struct-buffer element via its field address.
            if (_lfaBufferFields.TryGetValue(source.ToString(), out var lfa))
            {
                var lfaElemType = _structElementTypes[lfa.ParamIdx];
                var lfaLeaves = GenerateStructFieldPaths(lfaElemType);
                string lfaBn = GetParamBindingName(lfa.ParamIdx);
                Declare(target);
                if (lfa.LeafCount == 1)
                {
                    AppendLine($"{target} = {StructLeafFetchExpr(lfaLeaves[lfa.FirstLeaf], lfa.ElemIdx, lfaBn, lfaElemType.Size)};");
                    EmitStoreForward(loadVal, lfa.ParamIdx, lfa.ElemIdx, (loadVal.Source.Resolve() as LoadFieldAddress)?.Source, "",
                        sh => $"{target} = {sh}{lfaLeaves[lfa.FirstLeaf].Path};");
                }
                else
                {
                    // A nested struct field: its own flattened leaves are field_0..field_{n-1}, in order.
                    for (int k = 0; k < lfa.LeafCount; k++)
                        AppendLine($"{target}.field_{k} = {StructLeafFetchExpr(lfaLeaves[lfa.FirstLeaf + k], lfa.ElemIdx, lfaBn, lfaElemType.Size)};");
                    EmitStoreForward(loadVal, lfa.ParamIdx, lfa.ElemIdx, (loadVal.Source.Resolve() as LoadFieldAddress)?.Source, "",
                        sh => string.Concat(Enumerable.Range(0, lfa.LeafCount)
                            .Select(k => $"{target}.field_{k} = {sh}{lfaLeaves[lfa.FirstLeaf + k].Path}; ")));
                }
                return;
            }

            // Check for direct parameter load (View alias)
            if (loadVal.Source.Resolve() is global::ILGPU.IR.Values.Parameter param && param.Type is ViewType)
            {
                int paramOffset = KernelParamOffset;
                if (param.Index >= paramOffset)
                {
                    AppendLine($"// {target} aliases buffer param{param.Index}");
                    _leaParamMap[target.Name] = param.Index;
                    return;
                }
            }

            // Emulated 64-bit buffer access
            if (_emulatedVarMappings.TryGetValue(source.ToString(), out var emulInfo))
            {
                string baseIdxVar = $"{source}_base_idx";
                Declare(target);
                // Check if this sampler is already integer-typed
                bool emuSamplerIsInt = _bufferGlslTypes.TryGetValue(emulInfo.ParamIndex, out var emuSamplerType)
                    && (emuSamplerType == "int" || emuSamplerType == "uint");
                string emuBn = GetParamBindingName(emulInfo.ParamIndex);
                // u_paramN_offset is the view's first ELEMENT (64-bit), and each element is TWO texels, so the offset is scaled by 2
                // like the index (base_idx = index * 2). It was added unscaled, so a 64-bit sub-view at element k read from element
                // k/2, half a long early for odd k: a long view cast from an int buffer at ints 2..5 read ints 1..2 (ViewCast_*,
                // 2026-11-02). The store side was right: glWorker.js places stores at writeByteOffset = Index * ElementSize.
                // base_idx itself stays view-relative because the store path derives the element index from it.
                string emuFetchLo = $"texelFetch({emuBn}, ivec2(({baseIdxVar} + {emuBn}_offset * 2) % {emuBn}_tileW, ({baseIdxVar} + {emuBn}_offset * 2) / {emuBn}_tileW), 0).r";
                string emuFetchHi = $"texelFetch({emuBn}, ivec2(({baseIdxVar} + 1 + {emuBn}_offset * 2) % {emuBn}_tileW, ({baseIdxVar} + 1 + {emuBn}_offset * 2) / {emuBn}_tileW), 0).r";
                // Integer samplers already return int/uint; float samplers need floatBitsToUint
                string emuValLo = emuSamplerIsInt ? $"uint({emuFetchLo})" : $"floatBitsToUint({emuFetchLo})";
                string emuValHi = emuSamplerIsInt ? $"uint({emuFetchHi})" : $"floatBitsToUint({emuFetchHi})";
                if (emulInfo.IsF64)
                {
                    AppendLine($"{target} = f64_from_ieee754_bits(");
                    PushIndent();
                    AppendLine($"{emuValLo},");
                    AppendLine($"{emuValHi});");
                    PopIndent();
                }
                else
                {
                    AppendLine($"{target} = uvec2(");
                    PushIndent();
                    AppendLine($"{emuValLo},");
                    AppendLine($"{emuValHi});");
                    PopIndent();
                }
                EmitStoreForward(loadVal, emulInfo.ParamIndex, $"({baseIdxVar} >> 1)", loadVal.Source, target.Type, sh => $"{target} = {sh};");
                return;
            }

            // Cross-block pointer fix
            if (_crossBlockPointerExprs.TryGetValue(source.ToString(), out var inlineExpr))
            {
                string crossExpr = $"{inlineExpr}.r";
                // For integer samplers, texelFetch already returns int/uint; just cast to target type
                string castExpr = CastIfNeeded(crossExpr, target.Type);
                if (_hoistedPrimitives.Contains(loadVal))
                    AppendLine($"{target} = {castExpr};");
                else
                {
                    Declare(target);
                    AppendLine($"{target} = {castExpr};");
                }
                if (_leaParamMap.TryGetValue(source.ToString(), out var cbKey)
                    && _crossBlockIndexExprs.TryGetValue(source.ToString(), out var cbIndex))
                    EmitStoreForward(loadVal, cbKey, cbIndex, loadVal.Source, target.Type, sh => $"{target} = {sh};");
                return;
            }

            // SUB-WORD VIEW: extract sub-word value from packed 32-bit texel
            if (_subWordLEAVars.TryGetValue(source.ToString(), out var subWordParamIdx))
            {
                var idx = source.ToString();
                var elemSize = _subWordParams[subWordParamIdx];
                string swBn = GetParamBindingName(subWordParamIdx);
                string extractExpr;
                // u_paramN_offset is the view's first ELEMENT: it joins the element index BEFORE the
                // per-texel split (texel = (idx + offset) / K, shift from (idx + offset) % K). Adding it to
                // the texel index after the division read a byte SubView(5) from the wrong texel and
                // position (SubWordView_SubViewAtOddOffset_ReadAndWrite).
                if (_subWordQInt4Params.Contains(subWordParamIdx))
                {
                    // Packed 4-bit nibble extraction: 8 nibbles per R32I texel.
                    // texel = idx>>3, shift = (idx&7)*4, mask 0xF, sign-extend (signed QInt4).
                    var texelIdx = $"((({idx}) + {swBn}_offset) / 8)";
                    var shift = $"((({idx}) + {swBn}_offset) % 8) * 4";
                    var fetch = $"texelFetch({swBn}, ivec2({texelIdx} % {swBn}_tileW, {texelIdx} / {swBn}_tileW), 0).r";
                    var rawNib = $"(({fetch}) >> ({shift})) & 0xF";
                    extractExpr = _subWordUnsignedParams.Contains(subWordParamIdx)
                        ? $"({rawNib})"                                            // QUInt4: zero-extend (0..15)
                        : $"(({rawNib}) >= 8 ? ({rawNib}) - 16 : ({rawNib}))";     // QInt4: sign-extend (-8..7)
                }
                else if (_subWordFloat4Params.Contains(subWordParamIdx))
                {
                    // FP4 packed nibble extraction: 8 nibbles per R32I texel (same nibble addressing as
                    // QInt4), then decode the 4-bit E2M1 code to float.
                    var texelIdx = $"((({idx}) + {swBn}_offset) / 8)";
                    var shift = $"((({idx}) + {swBn}_offset) % 8) * 4";
                    var fetch = $"texelFetch({swBn}, ivec2({texelIdx} % {swBn}_tileW, {texelIdx} / {swBn}_tileW), 0).r";
                    var rawNib = $"(({fetch}) >> ({shift})) & 0xF";
                    extractExpr = $"_e2m1_to_f32(uint({rawNib}))";
                }
                else if (elemSize == 1)
                {
                    // Byte extraction: 4 bytes per texel
                    var texelIdx = $"((({idx}) + {swBn}_offset) / 4)";
                    var shift = $"((({idx}) + {swBn}_offset) % 4) * 8";
                    var fetch = $"texelFetch({swBn}, ivec2({texelIdx} % {swBn}_tileW, {texelIdx} / {swBn}_tileW), 0).r";
                    var rawByte = $"(({fetch}) >> ({shift})) & 0xFF";
                    if (_subWordFloat8Params.TryGetValue(subWordParamIdx, out bool fp8IsE4M3))
                        // FP8: same 1-byte storage, convert the raw byte to float (value computes as float).
                        extractExpr = $"{(fp8IsE4M3 ? "_e4m3_to_f32" : "_e5m2_to_f32")}(uint({rawByte}))";
                    else if (_subWordUnsignedParams.Contains(subWordParamIdx))
                        extractExpr = rawByte; // byte: zero-extend (0-255)
                    else
                        extractExpr = $"(({rawByte}) >= 128 ? ({rawByte}) - 256 : ({rawByte}))"; // sbyte: sign-extend
                }
                else if (_subWordFloat16Params.Contains(subWordParamIdx))
                {
                    // Float16 extraction: 2 halves per texel, call _f16_to_f32 helper.
                    // Helper from GLSLEmulationLibrary.F16Functions handles all cases:
                    // signed zero, denormals (flushed), normal, Inf, NaN. Previous
                    // inline code mishandled exp==0 denormals and exp==31 Inf/NaN.
                    var texelIdx = $"((({idx}) + {swBn}_offset) / 2)";
                    var shift = $"((({idx}) + {swBn}_offset) % 2) * 16";
                    var fetch = $"texelFetch({swBn}, ivec2({texelIdx} % {swBn}_tileW, {texelIdx} / {swBn}_tileW), 0).r";
                    var rawExpr = $"uint((({fetch}) >> ({shift})) & 0xFFFF)";
                    extractExpr = $"_f16_to_f32({rawExpr})";
                }
                else if (_subWordBFloat16Params.Contains(subWordParamIdx))
                {
                    // bfloat16 extraction: 2 bf16 per texel, call _bf16_to_f32 helper
                    // (same 2-byte sub-word texel layout as Float16, different conversion).
                    var texelIdx = $"((({idx}) + {swBn}_offset) / 2)";
                    var shift = $"((({idx}) + {swBn}_offset) % 2) * 16";
                    var fetch = $"texelFetch({swBn}, ivec2({texelIdx} % {swBn}_tileW, {texelIdx} / {swBn}_tileW), 0).r";
                    var rawExpr = $"uint((({fetch}) >> ({shift})) & 0xFFFF)";
                    extractExpr = $"_bf16_to_f32({rawExpr})";
                }
                else if (_subWordUnsignedParams.Contains(subWordParamIdx))
                {
                    // UInt16 extraction: 2 ushorts per texel, zero-extension
                    var texelIdx = $"((({idx}) + {swBn}_offset) / 2)";
                    var shift = $"((({idx}) + {swBn}_offset) % 2) * 16";
                    var fetch = $"texelFetch({swBn}, ivec2({texelIdx} % {swBn}_tileW, {texelIdx} / {swBn}_tileW), 0).r";
                    extractExpr = $"(({fetch}) >> ({shift})) & 0xFFFF"; // zero-extend: & 0xFFFF gives 0-65535
                }
                else // elemSize == 2, Int16
                {
                    // Int16 extraction: 2 shorts per texel, with sign extension
                    var texelIdx = $"((({idx}) + {swBn}_offset) / 2)";
                    var shift = $"((({idx}) + {swBn}_offset) % 2) * 16";
                    var fetch = $"texelFetch({swBn}, ivec2({texelIdx} % {swBn}_tileW, {texelIdx} / {swBn}_tileW), 0).r";
                    var rawExpr = $"(({fetch}) >> ({shift})) & 0xFFFF";
                    // Sign-extend: if bit 15 set, extend to full int negative
                    extractExpr = $"(({rawExpr}) >= 32768 ? ({rawExpr}) - 65536 : ({rawExpr}))";
                }
                if (_hoistedPrimitives.Contains(loadVal))
                    AppendLine($"{target} = {extractExpr};");
                else
                {
                    Declare(target);
                    AppendLine($"{target} = {extractExpr};");
                }
                EmitStoreForward(loadVal, subWordParamIdx, idx, loadVal.Source, target.Type, sh => $"{target} = {sh};");
                return;
            }

            // LEA-based buffer read via texelFetch
            if (_leaParamMap.TryGetValue(source.ToString(), out var leaParamIdx))
            {
                string leaBn = GetParamBindingName(leaParamIdx);
                // Check if this is a struct buffer load
                if (_structFieldCounts.TryGetValue(leaParamIdx, out var structFieldCount) && structFieldCount > 0)
                {
                    // Struct buffer: construct the struct from its fields' texels. The texture is the
                    // element array's raw bytes, one 32-bit texel per 4 bytes (glWorker.js
                    // uploadTextureData), so a field lives at byte (index + offset) * elementSize +
                    // fieldOffset - ILGPU's real layout, padding included. A 64-bit emulated field is
                    // TWO texels (lo, hi). u_paramN_offset is the SubView's first ELEMENT, so it is
                    // scaled by the element's texel count like the index.
                    if (_structElementTypes.TryGetValue(leaParamIdx, out var elemType))
                    {
                        var leaves = GenerateStructFieldPaths(elemType);
                        int elemSize = elemType.Size;
                        Declare(target);
                        foreach (var leaf in leaves)
                            AppendLine($"{target}{leaf.Path} = {StructLeafFetchExpr(leaf, source.ToString(), leaBn, elemSize)};");
                        EmitStoreForward(loadVal, leaParamIdx, source.ToString(), loadVal.Source, target.Type, sh => $"{target} = {sh};");
                        return;
                    }
                }

                // Non-struct: standard single-texel load
                string fetchExprStd = $"texelFetch({leaBn}, ivec2((int({source}) + {leaBn}_offset) % {leaBn}_tileW, (int({source}) + {leaBn}_offset) / {leaBn}_tileW), 0).r";
                // For integer samplers (isampler2D/usampler2D), texelFetch already returns int/uint.
                // For float samplers, texelFetch returns float; we may need floatBitsToInt/floatBitsToUint.
                bool samplerIsInt = _bufferGlslTypes.TryGetValue(leaParamIdx, out var samplerGlslType)
                    && (samplerGlslType == "int" || samplerGlslType == "uint");
                string castExpr;
                if (samplerIsInt)
                {
                    // Integer sampler: texelFetch returns int (isampler2D) or uint (usampler2D)
                    // Just cast to target type normally (int→int is identity, uint→int is cast)
                    castExpr = CastIfNeeded(fetchExprStd, target.Type);
                }
                else
                {
                    // Float sampler: texelFetch returns float
                    // For integer targets, we need bit-level reinterpretation
                    if (target.Type == "int")
                        castExpr = $"floatBitsToInt({fetchExprStd})";
                    else if (target.Type == "uint")
                        castExpr = $"floatBitsToUint({fetchExprStd})";
                    else
                        castExpr = CastIfNeeded(fetchExprStd, target.Type);
                }
                if (_hoistedPrimitives.Contains(loadVal))
                    AppendLine($"{target} = {castExpr};");
                else
                {
                    Declare(target);
                    AppendLine($"{target} = {castExpr};");
                }
                EmitStoreForward(loadVal, leaParamIdx, source.ToString(), loadVal.Source, target.Type, sh => $"{target} = {sh};");
                return;
            }

            // Standard load. A bool local read through an integer pointer cast (aliased to the local, see
            // GenerateCode(PointerCast)) converts: GLSL has no implicit bool <-> int.
            string loadExpr = source.ToString();
            if (source.Type == "bool" && target.Type != "bool")
                loadExpr = $"{target.Type}({source})";
            else if (source.Type != "bool" && target.Type == "bool")
                loadExpr = $"(({source}) != {source.Type}(0))";
            if (_hoistedPrimitives.Contains(loadVal))
                AppendLine($"{target} = {loadExpr};");
            else
            {
                Declare(target);
                AppendLine($"{target} = {loadExpr};");
            }
        }

        /// <summary>
        /// A pointer cast of a LOCAL scalar (a function-local GLSL variable is its own storage) aliases the local, so
        /// loads and stores through the cast reach it. The base emitted `v_cast = v_local; // ptrCast`, a COPY that the
        /// stores then went to: a `ref bool` written by an inlined helper (IL writes a bool through a byte pointer)
        /// never changed the local, and its bool-to-int copy did not compile ("cannot convert from 'bool' to 'highp
        /// int'"; RefBool_ThroughHelper_SetsAndReadsTheLocal, SpawnDev.Codecs SnappyDecompressorGpu).
        /// </summary>
        public override void GenerateCode(PointerCast value)
        {
            if (value.Value.Resolve() is Alloca alloca && !alloca.IsArrayAllocation(out _))
            {
                var source = Load(value.Value);
                if (!_allocaArrayNames.ContainsKey(source.Name) && !_leaParamMap.ContainsKey(source.Name))
                {
                    Bind(value, source);
                    return;
                }
            }
            base.GenerateCode(value);
        }

        /// <summary>
        /// The varying value of a store into output <paramref name="paramIdx"/> when its element is a sub-word FLOAT: the bit
        /// pattern as an int (Half <c>_f32_to_f16</c>, BFloat16 <c>_f32_to_bf16</c>, FP8 <c>_f32_to_e4m3</c> / <c>_f32_to_e5m2</c>),
        /// which the readback packs at the element; null for every other element type (the caller casts the value). Used by
        /// EVERY store path of an output (one slot, several slots, a cross-block pointer): only the one-store path encoded until
        /// 2026-12-01. Packed 4-bit stores (FP4, QInt4) throw: 8 elements share a texel and WebGL cannot repack them.
        /// </summary>
        /// <param name="paramIdx">The output parameter index.</param>
        /// <param name="val">The stored value (a GLSL float for the sub-word float types).</param>
        /// <returns>The encoded value, or null.</returns>
        private string? SubWordStoreValue(int paramIdx, object val)
        {
            if (_subWordFloat16Params.Contains(paramIdx))
                return $"int(_f32_to_f16({val}))";
            if (_subWordBFloat16Params.Contains(paramIdx))
                return $"int(_f32_to_bf16({val}))";
            if (_subWordFloat8Params.TryGetValue(paramIdx, out bool e4m3))
                return $"int({(e4m3 ? "_f32_to_e4m3" : "_f32_to_e5m2")}({val}))";
            if (_subWordFloat4Params.Contains(paramIdx))
            {
                // Packed 4-bit (FP4) store: FP4 is TRUE packed (8 nibbles/texel, [PackedBits(4)]), so a store would need the host
                // to repack at 8/texel - not wired on WebGL (no atomics for the nibble RMW). Fail loud, exactly like QInt4.
                // Reading a packed FP4 view on WebGL IS supported (nibble texelFetch + decode). (A widening store
                // floatBuf[i] = (float)fp4Buf[i] has a Float32 target and never gets here.)
                throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                    feature: "packed FP4 (Float4E2M1) in-kernel store",
                    backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                    remediation: "Packed 4-bit (Float4E2M1) stores need host-side 8-nibbles-per-texel " +
                        "repacking not yet wired on WebGL. Use WebGPU/CUDA/OpenCL/Wasm for packed writes; " +
                        "reading a packed FP4 view on WebGL is supported.");
            }
            if (_subWordQInt4Params.Contains(paramIdx))
            {
                // Packed 4-bit (QInt4) store: each thread writes ONE nibble but 8 share a texel - the host readback would have to
                // repack at 8 nibbles per texel (the byte path packs 4). Not wired: fail loud (no silent garbage).
                throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                    feature: "packed QInt4 in-kernel store",
                    backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                    remediation: "Packed 4-bit (QInt4) stores need host-side 8-nibbles-per-texel repacking " +
                        "not yet wired on WebGL. Use WebGPU/CUDA/OpenCL for packed writes; reading a packed " +
                        "QInt4 view on WebGL is supported.");
            }
            return null;
        }

        public override void GenerateCode(global::ILGPU.IR.Values.Store storeVal)
        {
            var address = Load(storeVal.Target);
            var val = Load(storeVal.Value);

            // Local array element write via LAEA pointer
            if (_leaArrayExprs.TryGetValue(address.Name, out var arrayExpr))
            {
                AppendLine($"{arrayExpr} = {val};");
                return;
            }

            // A store to ONE field of a struct-buffer element (dst[i].Key = x). Transform feedback writes whole
            // elements, so this needs a read-modify-write of the other fields; until that exists, fail loud -
            // before this check the store fell through to a plain local assignment and was silently lost.
            if (_lfaBufferFields.TryGetValue(address.ToString(), out var lfaStore))
                throw new NotSupportedException(
                    $"WebGL: storing a single field of a struct buffer element (param{lfaStore.ParamIdx}) is not supported - " +
                    "write the whole element (dst[i] = new T(...)) or use WebGPU/Wasm.");

            // Emulated 64-bit buffer store via TF output
            if (_emulatedVarMappings.TryGetValue(address.ToString(), out var emulInfo))
            {
                // Find the lo and hi TF varyings for this param. A thread that stores MULTIPLE
                // elements into this buffer (positional multi-store) gets one lo/hi pair PER
                // SLOT (EmitOutputVaryings' emuStoreCount branch) - route each sequential store
                // to its own slot's pair, mirroring the plain (non-emulated) multi-store path's
                // _currentStoreSlot bookkeeping, instead of always the single param-wide pair.
                int emuStoreCount = _outputStoreCount.GetValueOrDefault(emulInfo.ParamIndex, 1);
                OutputVaryingInfo? loOutput, hiOutput;
                if (emuStoreCount > 1)
                {
                    int emuSlot = GetStoreSlot(emulInfo.ParamIndex, storeVal);
                    _emulatedSlotIndex!.TryGetValue((emulInfo.ParamIndex, emuSlot, "lo"), out loOutput);
                    _emulatedSlotIndex!.TryGetValue((emulInfo.ParamIndex, emuSlot, "hi"), out hiOutput);
                }
                else
                {
                    _emulatedIndex!.TryGetValue((emulInfo.ParamIndex, "lo"), out loOutput);
                    _emulatedIndex!.TryGetValue((emulInfo.ParamIndex, "hi"), out hiOutput);
                }
                if (loOutput != null && hiOutput != null)
                {
                    if (emulInfo.IsF64)
                    {
                        // f64: vec2(hi_float, lo_float) double-float representation
                        // Must convert back to IEEE 754 bits via f64_to_ieee754_bits() → uvec2(lo, hi)
                        AppendLine($"{{");
                        AppendLine($"  uvec2 _ieee_bits = f64_to_ieee754_bits({val});");
                        AppendLine($"  {loOutput.VaryingName} = _ieee_bits.x;");
                        AppendLine($"  {hiOutput.VaryingName} = _ieee_bits.y;");
                        AppendLine($"}}");
                    }
                    else
                    {
                        // i64/u64: uvec2(lo, hi) — already uint components
                        AppendLine($"{loOutput.VaryingName} = {val}.x;");
                        AppendLine($"{hiOutput.VaryingName} = {val}.y;");
                    }
                    EmitStoreAddress(emulInfo.ParamIndex, GetStoreSlot(emulInfo.ParamIndex, storeVal), $"({address.Name}_base_idx >> 1)", val);
                }
                return;
            }

            // LEA-based buffer write → TF output
            if (_leaParamMap.TryGetValue(address.ToString(), out var leaParamIdx))
            {
                // Check if this is a struct buffer store
                if (_structFieldCounts.TryGetValue(leaParamIdx, out var structFieldCount) && structFieldCount > 0)
                {
                    // Struct buffer: decompose struct into per-field TF outputs. A 64-bit
                    // emulated field (IsEmulated64) owns TWO varyings (lo/hi) sharing its
                    // FieldIndex - group by field first so both shapes resolve correctly
                    // (a flat Math.Min(fieldPaths.Count, structOutputs.Count) zip breaks the
                    // moment any field is emulated, since counts then diverge).
                    var structOutputsByField = _outputVaryings
                        .Where(o => o.ParamIndex == leaParamIdx && o.FieldIndex >= 0)
                        .GroupBy(o => o.FieldIndex)
                        .ToDictionary(g => g.Key, g => g.ToList());
                    if (_structElementTypes.TryGetValue(leaParamIdx, out var elemType) && structOutputsByField.Count > 0)
                    {
                        var fieldPaths = GenerateStructFieldPaths(elemType);
                        for (int fi = 0; fi < fieldPaths.Count; fi++)
                        {
                            if (!structOutputsByField.TryGetValue(fi, out var fieldVaryings))
                                continue;
                            string fieldExpr = $"{val}{fieldPaths[fi].Path}";

                            if (fieldPaths[fi].IsEmulated64)
                            {
                                // uvec2 (i64) or vec2/vec4 (f64) register value - split into the
                                // lo/hi uint TF varyings, mirroring the non-struct emulated-64-bit
                                // store path above.
                                var loV = fieldVaryings.FirstOrDefault(o => o.EmulatedSuffix == "lo");
                                var hiV = fieldVaryings.FirstOrDefault(o => o.EmulatedSuffix == "hi");
                                if (loV == null || hiV == null) continue;
                                if (fieldPaths[fi].IsF64)
                                {
                                    AppendLine($"{{");
                                    AppendLine($"  uvec2 _ieee_bits_f{fi} = f64_to_ieee754_bits({fieldExpr});");
                                    AppendLine($"  {loV.VaryingName} = _ieee_bits_f{fi}.x;");
                                    AppendLine($"  {hiV.VaryingName} = _ieee_bits_f{fi}.y;");
                                    AppendLine($"}}");
                                }
                                else
                                {
                                    AppendLine($"{loV.VaryingName} = {fieldExpr}.x;");
                                    AppendLine($"{hiV.VaryingName} = {fieldExpr}.y;");
                                }
                                continue;
                            }

                            var fieldOutput = fieldVaryings[0];
                            // TF varying type matches the field's native type, so direct assignment
                            AppendLine($"{fieldOutput.VaryingName} = {fieldExpr};");
                        }
                        EmitStoreAddress(leaParamIdx, GetStoreSlot(leaParamIdx, storeVal), address.Name, val);
                        return;
                    }
                }

                // The value as the output's varying holds it: a sub-word float's bit pattern (Half, BFloat16, FP8), for EVERY
                // store of the output. It was applied to an output's ONE store only: with two or more store sites (a slot each)
                // the slot varying took CastIfNeeded(val) = int(value), so a Half 41 was stored as the integer 41, which the
                // readback wrote as the Half bits 0x0029 (2.4E-06). SpawnDev.ILGPU.ML's QkvPostImpl writes its K pair that way:
                // a Half KV cache on WebGL made GgufBatchDecoder emit token 0 (Tuvok 2026-12-01;
                // SubWordComputedStore_PairOrSingleBranch_*). Packed 4-bit stores are refused on every path (SubWordStoreValue).
                string? encodedStore = SubWordStoreValue(leaParamIdx, val);

                int storeCount = _outputStoreCount.GetValueOrDefault(leaParamIdx, 1);
                if (storeCount > 1)
                {
                    // Multi-store TF: this store address's slot (the next sequential one on first sight)
                    int slot = GetStoreSlot(leaParamIdx, storeVal);
                    _storeSlotIndex!.TryGetValue((leaParamIdx, slot), out var slotOutput);
                    if (slotOutput != null)
                    {
                        string tfValExpr = encodedStore ?? CastIfNeeded(val, slotOutput.GlslType ?? "float");
                        AppendLine($"{slotOutput.VaryingName} = {tfValExpr};");
                        EmitStoreAddress(leaParamIdx, slot, address.Name, val);
                        return;
                    }
                }

                _singleStoreIndex!.TryGetValue(leaParamIdx, out var output);
                if (output != null)
                {
                    // Sub-word float store (Half: _f32_to_f16, BFloat16, FP8): the bit pattern, cast to int for the varying; the
                    // host readback packs it at its element (2 or 4 per texel). _f32_to_f16 keeps a NaN's mantissa.
                    if (encodedStore != null)
                    {
                        AppendLine($"{output.VaryingName} = {encodedStore};");
                        EmitStoreAddress(leaParamIdx, GetStoreSlot(leaParamIdx, storeVal), address.Name, val);
                        return;
                    }

                    // Single-element TF output (one value per vertex invocation)
                    // GLSL ES 3.0: cast value to match output type if needed
                    string tfValExpr = CastIfNeeded(val, output.GlslType ?? "float");
                    AppendLine($"{output.VaryingName} = {tfValExpr};");
                    EmitStoreAddress(leaParamIdx, GetStoreSlot(leaParamIdx, storeVal), address.Name, val);
                    return;
                }
            }

            // Cross-block pointer → resolve to TF output if available
            if (_crossBlockPointerExprs.TryGetValue(address.ToString(), out _))
            {
                // Cross-block pointers should also map to TF outputs via _leaParamMap
                // (propagated through PushPhiValues). Try one more time.
                if (_leaParamMap.TryGetValue(address.ToString(), out var cbParamIdx))
                {
                    _paramFallbackIndex!.TryGetValue(cbParamIdx, out var cbOutput);
                    if (cbOutput != null)
                    {
                        string cbValExpr = SubWordStoreValue(cbParamIdx, val) ?? CastIfNeeded(val, cbOutput.GlslType ?? "float");
                        AppendLine($"{cbOutput.VaryingName} = {cbValExpr};");
                        EmitStoreAddress(cbParamIdx, GetStoreSlot(cbParamIdx, storeVal), address.Name, val);
                        return;
                    }
                }
                // A store no output captures would be dropped (the kernel ran without it): refuse it
                throw new NotSupportedException(
                    $"WebGL backend: a store through '{address}' in kernel '{Method?.Name ?? "unknown"}' has no transform feedback " +
                    "output to capture it (a pointer that crosses blocks and resolves to no output buffer).");
            }

            // What is left is a local variable. An address that leads back to a kernel parameter is a buffer no output captures (a view
            // inside a struct parameter): the store would be a local assignment and the write lost, with no error (2026-12-18,
            // ReadOnlyBuffers_EveryWriteReachesTheHost). Refuse it.
            if (StoreTargetIsAParameter(storeVal.Target.Resolve()))
                throw new NotSupportedException(
                    $"WebGL backend: kernel '{Method?.Name ?? "unknown"}' stores through '{address}', a buffer reached from a kernel parameter " +
                    "(for example a view inside a struct parameter) that no transform feedback output captures. Pass the view as its own " +
                    "kernel parameter, or use WebGPU or Wasm.");

            // GLSL ES 3.0: cast value to match address type if needed (bool <-> int explicitly: a bool local stored
            // through an integer pointer cast, see GenerateCode(PointerCast))
            string valExpr = address.Type == "bool" && val.Type != "bool" ? $"(({val}) != {val.Type}(0))"
                : address.Type != "bool" && val.Type == "bool" ? $"{address.Type}({val})"
                : CastIfNeeded(val, address.Type);
            AppendLine($"{address} = {valExpr};");
        }

        /// <summary>Does this store address derive from a kernel parameter (a buffer), rather than from a local variable?</summary>
        private static bool StoreTargetIsAParameter(Value v)
        {
            for (int depth = 0; depth < 32 && v != null; depth++)
            {
                switch (v)
                {
                    case global::ILGPU.IR.Values.Parameter: return true;
                    case Alloca: return false;
                    case LoadElementAddress lea: v = lea.Source.Resolve(); break;
                    case LoadArrayElementAddress laea: v = laea.Source.Resolve(); break;
                    case LoadFieldAddress lfa: v = lfa.Source.Resolve(); break;
                    case SubViewValue sub: v = sub.Source.Resolve(); break;
                    case AsAligned aligned: v = aligned.Source.Resolve(); break;
                    case ViewCast vc: v = vc.Value.Resolve(); break;
                    case PointerCast pc: v = pc.Value.Resolve(); break;
                    case AddressSpaceCast asc: v = asc.Value.Resolve(); break;
                    case GetField gf: v = gf.ObjectValue.Resolve(); break;
                    default: return false;
                }
            }
            return false;
        }

        public override void GenerateCode(NewView value)
        {
            var target = Load(value);
            var source = Load(value.Pointer);
            // Propagate the param mapping if source is a param alias
            if (_leaParamMap.TryGetValue(source.ToString(), out var paramIdx))
                _leaParamMap[target.Name] = paramIdx;

            // When source is a local-memory array alloca (tracked via
            // _allocaArrayNames), forward the NewView target to the same backing array.
            // GLSL ES 3.0 doesn't allow array-value assignment (`int tmp2[N] = tmp1;` is
            // invalid), so we can't emit a true copy. Instead, subsequent `target[i]`
            // accesses must resolve to the source's backing array. Without this, the
            // NewView target was declared-without-declaration (just a comment) and later
            // references produced "undeclared identifier v_X" at GLSL compile time
            // - the symptom Tuvok's 2026-04-24 VP9 iDCT 8x8 report surfaced on WebGL.
            if (_allocaArrayNames.TryGetValue(source.Name, out var backingArray))
            {
                valueVariables[value] = source;
                _allocaArrayNames[target.Name] = backingArray;
                AppendLine($"// NewView: aliased to local alloca backing {backingArray} (no emit)");
                return;
            }

            AppendLine($"// NewView: {target} aliases {source}");
        }

        /// <summary>
        /// Handles ArrayView.Length: traces the view back to its kernel parameter
        /// and emits a reference to the u_param{N}_length uniform.
        /// This uniform is already declared by EmitParameterDeclarations and set at dispatch time.
        /// </summary>
        public override void GenerateCode(GetViewLength value)
        {
            var target = Load(value);

            // Trace the view back to its kernel parameter
            var param = ResolveToParameter(value.View);
            if (param != null && param.Index >= KernelParamOffset)
            {
                // GetViewLength returns long (Int64). In emulated i64 mode, the GLSL type is uvec2.
                // We must construct uvec2(uint(length), 0u) rather than assigning int directly.
                string glslType = TypeGenerator[value.Type];
                string lengthExpr;
                if (glslType == "uvec2")
                {
                    // Emulated i64: wrap the int length as uvec2(uint(len), 0u)
                    lengthExpr = $"uvec2(uint(u_param{param.Index}_length), 0u)";
                }
                else
                {
                    // Non-emulated path (shouldn't happen for long, but be safe)
                    lengthExpr = $"u_param{param.Index}_length";
                }
                EmitHoistedOrTypedAssignment(value, target, lengthExpr);
            }
            else if (LocalArrayViewOf(value.View) is NewView localView)
            {
                // A view of a LOCAL array (LocalMemory.Allocate) carries its length; it traces to no parameter, so its
                // length was the 0 fallback below: a loop to `view.Length` ran zero times and `x % view.Length` broke
                // the draw (INVALID_OPERATION) - LocalViewHelpers_LocalMemoryThroughHelpers_MatchHost, 2026-11-09.
                string glslType = TypeGenerator[value.Type];
                string length = Load(localView.Length).ToString();
                string lengthType = TypeGenerator[localView.Length.Type];
                string lengthExpr = glslType == lengthType ? length
                    : glslType == "uvec2" ? $"uvec2(uint({length}), 0u)"
                    : lengthType == "uvec2" ? $"int(({length}).x)"
                    : $"{glslType}({length})";
                EmitHoistedOrTypedAssignment(value, target, lengthExpr);
            }
            else
            {
                // A view that traces to no parameter and no local array: its length is unknown here. This emitted 0 (a
                // loop to view.Length ran zero times); the base handler throws instead.
                base.GenerateCode(value);
            }
        }

        /// <summary>The view of a LOCAL allocation (LocalMemory.Allocate) behind <paramref name="view"/>, through casts.</summary>
        private static NewView? LocalArrayViewOf(Value view)
        {
            var current = view.Resolve();
            while (current is AddressSpaceCast or AsAligned)
                current = current is AddressSpaceCast cast ? cast.Value.Resolve() : ((AsAligned)current).Source.Resolve();
            if (current is not NewView newView) return null;
            var pointer = newView.Pointer.Resolve();
            while (pointer is AddressSpaceCast pointerCast)
                pointer = pointerCast.Value.Resolve();
            return pointer is Alloca { AddressSpace: MemoryAddressSpace.Local } ? newView : null;
        }

        /// <summary>
        /// SetField on a body-struct param — suppress the emit. ILGPU's IR sometimes
        /// produces field-by-field SetFields when a struct value flows through PHI
        /// or partial-update paths; for body structs we don't materialize a GLSL
        /// struct (its fields are accessed via per-field samplers / scalar uniforms),
        /// so emitting `v_0.field_N = ...` would reference an undeclared identifier.
        /// All real consumption of body-struct fields goes through GetField + LEA hooks.
        /// </summary>
        public override void GenerateCode(SetField value)
        {
            // Suppress writes targeting a body-struct param's value or a chain rooted at one.
            var rootParam = ResolveToParameter(value.ObjectValue);
            if (rootParam != null && _bodyStructParamsGL.ContainsKey(rootParam.Index))
            {
                AppendLine($"// SetField on body-struct param {rootParam.Index} field {value.FieldSpan.Index} (suppressed; per-field samplers handle access)");
                return;
            }
            base.GenerateCode(value);
        }

        public override void GenerateCode(GetField value)
        {
            if (_hoistedIndexFields.Contains(value)) return;

            // Body-struct field access redirect. Walk the GetField chain back to the
            // root parameter. If the chain ends at a body-struct param AND the
            // immediate-outermost GetField references a view field, suppress the
            // standard struct.field_N emit — the LEA hook handles real buffer access,
            // and intermediate GetFields (extracting BaseView / stride / length from
            // an ArrayView1D wrapper) are no-ops or trivial uniform references.
            if (TryFindBodyStructRoot(value, out var bsRootParam, out var rootFieldInfo, out int chainDepth))
            {
                int fi = value.FieldSpan.Index;
                var target = Load(value);
                if (rootFieldInfo.IsViewMetadata)
                {
                    // ArrayView wrapper metadata fields (Length, Dense flag). Emit a
                    // length-uniform reference for Int64 lengths or a 0 placeholder
                    // for the Dense flag. Important: must intercept here so the
                    // standard GenerateCode(GetField) doesn't fall through to a
                    // 2D-view stride emit and reference an undeclared uniform.
                    string typeName = TypeGenerator[value.Type];
                    string metadataExpr = typeName switch
                    {
                        "uvec2" => $"i64_from_i32({rootFieldInfo.BindingName}_length)",
                        "int" => $"{rootFieldInfo.BindingName}_length",
                        "uint" => $"{rootFieldInfo.BindingName}_length",
                        _ => $"{typeName}(0)"
                    };
                    EmitHoistedOrTypedAssignment(value, target, metadataExpr);
                    return;
                }
                if (rootFieldInfo.IsView)
                {
                    // The root field is a view (raw or wrapped). The kernel body's
                    // LEA hook recognizes the GetField chain via TryResolveBodyStructField.
                    // No GLSL emit needed for any link in the chain.
                    if (chainDepth == 1)
                    {
                        // Outer GetField: GetField(bodyParam, fi) returning the view (or wrapper)
                        AppendLine($"// body-struct view field {bsRootParam.Index}.{rootFieldInfo.ClrFieldName} (handled by LEA hook)");
                        return;
                    }
                    // Inner GetField step (e.g. ArrayView1D wrapper unwrap to BaseView,
                    // or further unwrap of BaseView to its underlying pointer / length).
                    // Emit either a no-op comment (BaseView pointer extraction — covered
                    // by LEA hook) or a length-uniform reference for the wrapper's
                    // outer Length field.
                    if (chainDepth == 2 && fi == 0)
                    {
                        AppendLine($"// body-struct view-chain step {bsRootParam.Index}.{rootFieldInfo.ClrFieldName} (handled by LEA hook)");
                        return;
                    }
                    if (chainDepth == 2 && fi == 1)
                    {
                        // ArrayView1D wrapper Length field
                        EmitHoistedOrTypedAssignment(value, target, $"{rootFieldInfo.BindingName}_length");
                        return;
                    }
                    // Anything else in the chain (stride extraction, BaseView's own
                    // sub-fields like Buffer/Index/Length) — emit a no-op. The actual
                    // buffer access bypasses these intermediate values via the LEA hook.
                    AppendLine($"// body-struct view-chain depth-{chainDepth} fi={fi} {bsRootParam.Index}.{rootFieldInfo.ClrFieldName} (no-op; LEA handles)");
                    return;
                }
                if (rootFieldInfo.IsScalar && chainDepth == 1)
                {
                    // Direct scalar field of body struct.
                    EmitHoistedOrTypedAssignment(value, target, rootFieldInfo.BindingName);
                    return;
                }
            }

            // Check if this is a kernel parameter (View) field access
            // Guard: when the object is a struct loaded from a struct buffer, we must use
            // standard field access. ResolveToParameter would incorrectly traverse through
            // the struct Load back to the View parameter. We detect this by checking if the
            // object's Load source traces back to a LEA param that has struct field counts.
            bool isLoadedStructFromBuffer = false;
            if (value.ObjectValue.Resolve() is global::ILGPU.IR.Values.Load objLoad
                && _leaParamMap.TryGetValue(Load(objLoad.Source).Name, out var objLeaParamIdx)
                && _structFieldCounts.ContainsKey(objLeaParamIdx))
            {
                isLoadedStructFromBuffer = true;
            }
            // A value loaded through a FIELD address (a nested struct inside a struct element, `buf[i].Inner`) is element data,
            // never the view parameter. Before 5.4.15-local.3 its fields resolved back to the view and read as the buffer alias,
            // 0 and u_paramN_length (BackendTestBase.VectorAccess's 20-byte struct: invalid GLSL).
            if (value.ObjectValue.Resolve() is global::ILGPU.IR.Values.Load fieldLoad
                && fieldLoad.Source.Resolve() is LoadFieldAddress)
            {
                isLoadedStructFromBuffer = true;
            }
            if (!isLoadedStructFromBuffer &&
                ResolveToParameter(value.ObjectValue) is global::ILGPU.IR.Values.Parameter param)
            {
                int paramOffset = KernelParamOffset;
                if (param.Index >= paramOffset)
                {
                    IsMultiDim(param.ParameterType, out var isMultiDim, out var isView, out var is1DView, out var is2DView, out var is3DView);
                    if (isView)
                    {
                        var target = Load(value);
                        string prefix = DeclarationPrefix(value, target, $"{TypeGenerator[value.Type]} ");

                        if (value.FieldSpan.Index == 0)
                        {
                            // Field 0: buffer pointer alias
                            _leaParamMap[target.Name] = param.Index;
                            AppendLine($"// {target} = buffer alias for param{param.Index}");
                            return;
                        }

                        // Buffer length via uniform
                        string totalLen = $"u_param{param.Index}_length";

                        if (is2DView)
                        {
                            // Stride fields: some may be Int64 (→ uvec2), some Int32 (→ int).
                            // Wrap with i64_from_i32() only when the target type is uvec2.
                            string glslType = TypeGenerator[value.Type];
                            bool needsI64 = glslType == "uvec2";
                            switch (value.FieldSpan.Index)
                            {
                                case 1:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[0]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[0];");
                                    return;
                                case 2:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[1]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[1];");
                                    return;
                                case 3:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[0]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[0];");
                                    return;
                            }
                        }
                        else if (is3DView)
                        {
                            // Same type-aware conversion as 2D
                            string glslType = TypeGenerator[value.Type];
                            bool needsI64 = glslType == "uvec2";
                            switch (value.FieldSpan.Index)
                            {
                                case 1:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[0]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[0];");
                                    return;
                                case 2:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[1]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[1];");
                                    return;
                                case 3:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[2]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[2];");
                                    return;
                                case 4:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[0]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[0];");
                                    return;
                                case 5:
                                    if (needsI64) AppendLine($"{prefix}{target} = i64_from_i32(u_param{param.Index}_stride[0] * u_param{param.Index}_stride[1]);");
                                    else AppendLine($"{prefix}{target} = u_param{param.Index}_stride[0] * u_param{param.Index}_stride[1];");
                                    return;
                            }
                        }
                        else if (is1DView)
                        {
                            // Flattened ArrayView1D<T, TStride> field layout depends on the
                            // base ArrayView<T> shape AND the stride. For Stride1D.Dense
                            // (empty struct) the layout is (Buffer, Length); for strided
                            // 1D views it can be (Buffer, Index, Length) or (Buffer,
                            // Length, Stride). The FieldSpan.Index alone does not
                            // distinguish — case 1 might be either Index (i32) or Length
                            // (i64). Type-drive the dispatch instead: Length is the only
                            // i64 leaf in any 1D view layout, so emulated-i64 (`uvec2`)
                            // type at case 1 OR case 2 means we want lenExpr1D. Plain int
                            // at the same indices is the Index/stride-offset slot.
                            string glslType1D = TypeGenerator[value.Type];
                            bool needsI64_1D = glslType1D == "uvec2";
                            string zeroExpr1D = needsI64_1D ? "uvec2(0u)" : "0";
                            string lenExpr1D = needsI64_1D ? $"uvec2(uint({totalLen}), 0u)" : totalLen;
                            switch (value.FieldSpan.Index)
                            {
                                case 1:
                                    if (needsI64_1D)
                                        AppendLine($"{prefix}{target} = {lenExpr1D};"); // Length (Dense layout: Buffer, Length)
                                    else
                                        AppendLine($"{prefix}{target} = {zeroExpr1D};"); // Index/stride offset (= 0 for non-SubView)
                                    return;
                                case 2: AppendLine($"{prefix}{target} = {lenExpr1D};"); return; // Length (post-Index layout)
                            }
                        }

                        {
                            string glslTypeFb = TypeGenerator[value.Type];
                            string lenExprFb = glslTypeFb == "uvec2" ? $"uvec2(uint({totalLen}), 0u)" : totalLen;
                            AppendLine($"{prefix}{target} = {lenExprFb};");
                        }
                        return;
                    }
                }

                // Kernel index parameter field access
                if (param.Index < paramOffset)
                {
                    var target = Load(value);
                    var source = Load(value.ObjectValue);
                    string prefix = DeclarationPrefix(value, target, "int ");

                    // (an explicitly grouped kernel's Index2D / Index3D argument is an ivec2 / ivec3 too: ExplicitIndexComponents)
                    if (EntryPoint.IndexType == IndexType.Index2D || ExplicitIndexComponents == 2)
                    {
                        string comp = value.FieldSpan.Index == 0 ? "x" : "y";
                        AppendLine($"{prefix}{target} = {source}.{comp};");
                        return;
                    }
                    else if (EntryPoint.IndexType == IndexType.Index3D || ExplicitIndexComponents == 3)
                    {
                        string comp = value.FieldSpan.Index switch { 0 => "x", 1 => "y", _ => "z" };
                        AppendLine($"{prefix}{target} = {source}.{comp};");
                        return;
                    }
                    else if (EntryPoint.IndexType == IndexType.Index1D)
                    {
                        if (value.FieldSpan.Index == 0)
                            AppendLine($"{prefix}{target} = {source};");
                        else
                            AppendLine($"{prefix}{target} = 0;");
                        return;
                    }
                }
            }

            // Standard field access
            base.GenerateCode(value);
        }

        public override void GenerateCode(BinaryArithmeticValue value)
        {
            var target = Load(value);
            var left = Load(value.Left);
            var right = Load(value.Right);
            string prefix = DeclarationPrefix(value, target, $"{TypeGenerator[value.Type]} ");

            var leftType = TypeGenerator[value.Left.Type];
            var rightType = TypeGenerator[value.Right.Type];
            bool isEmulatedF64 = Backend.IsF64Type(leftType) || Backend.IsF64Type(rightType);
            bool isEmulatedI64 = Backend.EnableI64Emulation && (leftType == "uvec2" || rightType == "uvec2");

            if (isEmulatedF64)
            {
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
                if (emulFunc != null) { AppendLine($"{prefix}{target} = {emulFunc}({left}, {right});"); return; }
            }

            if (isEmulatedI64)
            {
                // both operands widened from 32 bits: a 32 x 32 -> 64 multiply (TryWideningMultiplyExpr)
                if (TryWideningMultiplyExpr(value) is string wideningMultiply)
                {
                    AppendLine($"{prefix}{target} = {wideningMultiply};");
                    return;
                }
                string? emulFunc = value.Kind switch
                {
                    BinaryArithmeticKind.Add => "i64_add",
                    BinaryArithmeticKind.Sub => "i64_sub",
                    BinaryArithmeticKind.Mul => "i64_mul",
                    // `/` and `%` on the uvec2 divided the two words independently
                    BinaryArithmeticKind.Div => value.IsUnsigned ? "u64_div" : "i64_div",
                    BinaryArithmeticKind.Rem => value.IsUnsigned ? "u64_rem" : "i64_rem",
                    BinaryArithmeticKind.And => "i64_and",
                    BinaryArithmeticKind.Or => "i64_or",
                    BinaryArithmeticKind.Xor => "i64_xor",
                    BinaryArithmeticKind.Shl => "i64_shl",
                    // NOT resolved for Shr here - `>>` on an unsigned emu-i64 value must
                    // route through `u64_shr` (logical shift), not `i64_shr` (arithmetic,
                    // sign-extends from the high word's top bit). Handled explicitly below
                    // instead of via this table, matching GLSLCodeGenerator.GenerateCode
                    // (BinaryArithmeticValue)'s `value.IsUnsigned ? "u64_shr" : "i64_shr"`.
                    // Bug #5 (2026-09-22): this table unconditionally picked i64_shr for
                    // BOTH signed and unsigned right shifts when the shift was emitted
                    // directly in the kernel body (as opposed to inside a standalone
                    // NoInlining GLSL function, which already went through the correct
                    // base-class path) - Rotr(x, n) = u64_shr(x,n) | i64_shl(x,64-n)
                    // silently sign-extended instead of zero-filling whenever the shifted
                    // value's high word had its top bit set, corrupting the result. Found
                    // via NoInliningBlakeShapedCall9InlineTraceTest.
                    BinaryArithmeticKind.Shr => value.IsUnsigned ? "u64_shr" : "i64_shr",
                    // GLSL min()/max() on a uvec2 compare the two words independently.
                    BinaryArithmeticKind.Min => value.IsUnsigned ? "u64_min" : "i64_min",
                    BinaryArithmeticKind.Max => value.IsUnsigned ? "u64_max" : "i64_max",
                    _ => null
                };
                if (emulFunc != null)
                {
                    if (value.Kind == BinaryArithmeticKind.Shl || value.Kind == BinaryArithmeticKind.Shr)
                        AppendLine($"{prefix}{target} = {ConstantEmulatedShiftOrCall(emulFunc, left.ToString(), value.Right, right.ToString())};");
                    else
                        AppendLine($"{prefix}{target} = {emulFunc}({left}, {right});");
                    return;
                }
            }

            // Standard ops
            if (value.Kind == BinaryArithmeticKind.Min || value.Kind == BinaryArithmeticKind.Max)
            {
                string func = value.Kind == BinaryArithmeticKind.Min ? "min" : "max";
                AppendLine($"{prefix}{target} = {func}({left}, {right});");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.PowF)
            {
                // GLSL ES 3.0: pow(x, y) is undefined for x < 0; ANGLE typically emits
                // it as exp(y * log(x)) and log(negative_x) is NaN. Mirror the base
                // GLSLCodeGenerator fix: when the exponent is a constant non-negative
                // integer (0..8), expand to repeated multiplication. Otherwise fall
                // through to native pow(). Surfaced 2026-05-04 by Data's WebGL
                // DistilBERT/SemanticSearch/GPT-2 LayerNorm `(x - mean)^2`.
                if (value.Right.Resolve() is PrimitiveValue pv)
                {
                    float pf = pv.BasicValueType == BasicValueType.Float32 || pv.BasicValueType == BasicValueType.Float16
                        ? pv.Float32Value
                        : (pv.BasicValueType == BasicValueType.Float64 ? (float)pv.Float64Value : float.NaN);
                    if (!float.IsNaN(pf) && pf >= 0f && pf <= 8f && pf == (int)pf)
                    {
                        int n = (int)pf;
                        if (n == 0) { AppendLine($"{prefix}{target} = 1.0;"); return; }
                        if (n == 1) { AppendLine($"{prefix}{target} = {left};"); return; }
                        var sb = new StringBuilder();
                        sb.Append(left);
                        for (int i = 1; i < n; i++) sb.Append(" * ").Append(left);
                        AppendLine($"{prefix}{target} = {sb};");
                        return;
                    }
                }
                // Runtime-safe pow for the case where the exponent isn't a literal
                // PrimitiveValue (e.g., loaded from an ONNX initializer ArrayView -
                // DistilBERT LayerNorm `(x - mean)^pow_const_2.0` per Data's
                // 2026-05-04 first-divergent capture). For x >= 0, native pow.
                // For x < 0, pow(abs(x), y) with sign correction for odd integer y.
                // Unless MathMode.Fast: _f32_pow (.NET's special cases around GLSL pow; GLSLEmulationLibrary.F32PowAtan2Functions)
                if (CorrectlyRoundedF32 && TypeGenerator[value.Type] == "float")
                {
                    AppendLine($"{prefix}{target} = _f32_pow({left}, {right});");
                    return;
                }
                AppendLine($"{prefix}{target} = ({left} >= 0.0 ? pow({left}, {right}) : pow(abs({left}), {right}) * (mod({right}, 2.0) >= 1.0 ? -1.0 : 1.0));");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.Atan2F)
            {
                // Unless MathMode.Fast: _f32_atan2 (.NET's special cases around GLSL atan(y, x))
                AppendLine(CorrectlyRoundedF32 && TypeGenerator[value.Type] == "float"
                    ? $"{prefix}{target} = _f32_atan2({left}, {right});"
                    : $"{prefix}{target} = atan({left}, {right});");
                return;
            }

            // CopySign: GLSL ES 3.0 has no copysign built-in.
            // Can't use abs(x)*sign(y) because sign(0)=0 which zeroes the result.
            // Use a ternary to handle the zero case correctly.
            if (value.Kind == BinaryArithmeticKind.CopySignF)
            {
                AppendLine($"{prefix}{target} = {CopySignExpression(left.ToString(), right.ToString())};");
                return;
            }

            // Float remainder — GLSL ES 3.0 does not support % for floats
            if (value.Kind == BinaryArithmeticKind.Rem && (leftType == "float" || leftType.StartsWith("float")))
            {
                // C# float % truncates (fmod): -7.5f % 2f == -1.5f. floor() gave the floored modulo (0.5).
                AppendLine($"{prefix}{target} = {left} - {right} * trunc({left} / {right});");
                return;
            }

            // Check if this is a boolean operation. GLSL requires logical operators
            // (&&, ||) for booleans, not bitwise (&, |).
            string op;
            var resultGlslType = TypeGenerator[value.Type];
            bool isBoolOp = resultGlslType == "bool"
                || TypeGenerator[value.Left.Type] == "bool"
                || booleanVariables.Contains(target.Name);
            if (isBoolOp && value.Kind == BinaryArithmeticKind.And)
                op = "&&";
            else if (isBoolOp && value.Kind == BinaryArithmeticKind.Or)
                op = "||";
            // GLSL has no `^` on bool: XOR of two bools is `!=` (ANGLE: "no operation '^' exists that takes ... 'bool'";
            // BoolXor_TwoComparisons_MatchHost, 2026-11-09)
            else if (isBoolOp && value.Kind == BinaryArithmeticKind.Xor)
                op = "!=";
            else
                op = GetArithmeticOp(value.Kind);

            // GLSL ES 3.0: shift-left of a signed int where the result would set
            // the sign bit is UNDEFINED behavior — Chrome ANGLE produces
            // 0x80000001 instead of 0x80000000 for `0x800000 << 8`. ILGPU's IL
            // `shl` opcode is signedness-agnostic and has no `.un` variant, so
            // the IR can't carry a per-shift IsUnsigned flag. Fix unconditionally:
            // emit `int(uint(left) << uint(right))` for integer shifts so the GLSL
            // compiler uses the well-defined unsigned-shift semantics. Bit pattern
            // is identical to signed shift for every non-overflowing case
            // (verified in tests). Surfaced 2026-05-04 by Tests23_BareUintShift.
            if ((value.Kind == BinaryArithmeticKind.Shl || value.Kind == BinaryArithmeticKind.Shr)
                && (leftType == "int" || leftType == "uint")
                && (rightType == "int" || rightType == "uint"))
            {
                // For Shr, only switch to unsigned when the IR flagged it (`.un` IL).
                // Signed right-shift is well-defined and we must preserve sign extension.
                bool useUnsigned = value.Kind == BinaryArithmeticKind.Shl || value.IsUnsigned;
                if (useUnsigned)
                {
                    AppendLine($"{prefix}{target} = {resultGlslType}(uint({left}) {op} uint({right}));");
                    return;
                }
            }

            // An integer division or remainder by a CONSTANT zero (a branch the kernel never takes at run time, e.g.
            // SpawnDev.Codecs VorbisResidueAccumulateGpu's lookup-type-1 loop called with quantvals = 0) is undefined in
            // GLSL, and the D3D compiler behind ANGLE acted on it at compile time: the shader stored NOTHING (its transform
            // feedback came back empty, every element kept its old value, no error). Emit WGSL's defined result instead
            // (x / 0 = x, x % 0 = 0) and never the division. A divisor that is zero only at run time is unaffected.
            if ((value.Kind == BinaryArithmeticKind.Div || value.Kind == BinaryArithmeticKind.Rem)
                && (resultGlslType == "int" || resultGlslType == "uint")
                && IsConstantZero(value.Right))
            {
                string defined = value.Kind == BinaryArithmeticKind.Div ? $"{resultGlslType}({left})" : $"{resultGlslType}(0)";
                AppendLine($"{prefix}{target} = {defined}; // {(value.Kind == BinaryArithmeticKind.Div ? "/" : "%")} by constant 0");
                return;
            }

            // Sister fix to the Shl/Shr unsigned cast. GLSL ES 3.0 `int / int` and
            // `int % int` are signed div/rem; for high-bit-set i32-as-uint operands
            // the result is wrong. Tuvok's `OpusRangeDecoderGpu_DecodeUint` on WebGL
            // 2026-05-04: `0x80000000u / 6u` returned `0xEAAAAAAB` instead of
            // `0x15555555`. Cast through uint when the IR flagged the op as unsigned.
            // Bit pattern preserved on cast back to int (or stays as uint).
            if ((value.Kind == BinaryArithmeticKind.Div || value.Kind == BinaryArithmeticKind.Rem)
                && value.IsUnsigned
                && (leftType == "int" || leftType == "uint")
                && (rightType == "int" || rightType == "uint"))
            {
                AppendLine($"{prefix}{target} = {resultGlslType}(uint({left}) {op} uint({right}));");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.Mul && resultGlslType == "float"
                && !Backend.Context.Properties.FloatingPointContraction)
            {
            // ⚠️ ANGLE's D3D compiler contracts a * b + c into one mad (rounding once), and GLSL ES 3.0 has no
            // `precise`: FloatContraction_PlainMulAdd failed 1024 of 1024 on WebGL (2026-11-08). OR-ing the product's bits
            // with a zero the compiler cannot prove (gl_VertexID >> 31: the vertex shader's id is never negative) makes the
            // rounded product opaque, so it is never fused. Skipped when the context opts in to contraction.
                AppendLine($"{prefix}{target} = uintBitsToFloat(floatBitsToUint({left} * {right}) | uint(gl_VertexID >> 31));");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.Div && resultGlslType == "float" && CorrectlyRoundedF32
                && TypeGenerator[value.Left.Type] == "float" && TypeGenerator[value.Right.Type] == "float")
            {
                // correctly rounded, as .NET (GLSL ES allows 2.5 ulp; GLSLEmulationLibrary.F32CorrectlyRoundedFunctions)
                AppendLine($"{prefix}{target} = _f32_div_rn({left}, {right});");
                return;
            }

            AppendLine($"{prefix}{target} = {left} {op} {right};");
        }


        public override void GenerateCode(TernaryArithmeticValue value)
        {
            var target = Load(value);
            var first = Load(value.First);
            var second = Load(value.Second);
            var third = Load(value.Third);
            string prefix = DeclarationPrefix(value, target, $"{TypeGenerator[value.Type]} ");

            var firstType = TypeGenerator[value.First.Type];
            bool isEmulatedF64 = Backend.IsF64Type(firstType);

            if (isEmulatedF64)
            {
                // MultiplyAdd rounds once (exact in the Ieee mode); MultiplyAddEstimate may round twice.
                AppendLine(value.Kind == TernaryArithmeticKind.MultiplyAdd
                    ? $"{prefix}{target} = f64_fma({first}, {second}, {third});"
                    : $"{prefix}{target} = f64_add(f64_mul({first}, {second}), {third});");
                return;
            }

            // Fall back: GLSL ES 3.0 has no fma() — emulate with a*b+c
            AppendLine($"{prefix}{target} = ({first} * {second} + {third});");
        }

        public override void GenerateCode(CompareValue value)
        {
            var target = Load(value);
            var left = Load(value.Left);
            var right = Load(value.Right);
            string prefix = DeclarationPrefix(value, target, "bool ");

            var leftType = TypeGenerator[value.Left.Type];
            bool isEmulatedF64 = Backend.IsF64Type(leftType);
            bool isEmulatedI64 = Backend.EnableI64Emulation && leftType == "uvec2";

            if (isEmulatedF64)
            {
                string? f = value.Kind switch
                {
                    CompareKind.LessThan => "f64_lt", CompareKind.LessEqual => "f64_le",
                    CompareKind.GreaterThan => "f64_gt", CompareKind.GreaterEqual => "f64_ge",
                    CompareKind.Equal => "f64_eq", CompareKind.NotEqual => "f64_ne", _ => null
                };
                if (f != null)
                {
                    // IEEE 754 unordered compare: NaN forces TRUE except NotEqual.
                    // ILGPU's IR negates `clt+brfalse` to `cge+brtrue [Unordered]`;
                    // an ordered cge for NaN is FALSE so the bit gets set.
                    if (value.IsUnsignedOrUnordered && value.Kind != CompareKind.NotEqual)
                    {
                        AppendLine(
                            $"{prefix}{target} = (f64_is_nan({left}) || f64_is_nan({right})) || {f}({left}, {right});");
                    }
                    else
                    {
                        AppendLine($"{prefix}{target} = {f}({left}, {right});");
                    }
                    return;
                }
            }

            if (isEmulatedI64)
            {
                AppendLine($"{prefix}{target} = {EmulatedI64CompareFunction(value)}({left}, {right});");
                return;
            }

            string op = GetCompareOp(value.Kind);

            bool isFloatScalar = (value.Left.BasicValueType == BasicValueType.Float32
                || value.Left.BasicValueType == BasicValueType.Float16);

            // Two cases for f32 NaN safety - mirror of WGSL fix:
            //   1. Unordered LT/LE/GT/GE: emit `is_nan(l) || is_nan(r) || (l op r)`.
            //   2. Equal/NotEqual: drivers may compare NaN bit patterns as equal.
            //      Always apply NaN guard for IEEE-strict semantics.
            // Diagnosed against FloatNaNComparisonTest 2026-04-29.
            bool isNativeFloatUnordered = isFloatScalar && value.IsUnsignedOrUnordered
                && value.Kind != CompareKind.NotEqual
                && value.Kind != CompareKind.Equal;
            bool isNativeFloatEqualLike = isFloatScalar
                && (value.Kind == CompareKind.Equal || value.Kind == CompareKind.NotEqual);

            if (isNativeFloatUnordered)
            {
                // Inline the bit-pattern NaN check (exponent all 1s AND mantissa
                // nonzero) so we don't depend on _f32_is_nan_bits being included
                // — that helper is only emitted with the f64 emulation library.
                string LIsNaN = $"((floatBitsToUint({left}) & 0x7F800000u) == 0x7F800000u && (floatBitsToUint({left}) & 0x007FFFFFu) != 0u)";
                string RIsNaN = $"((floatBitsToUint({right}) & 0x7F800000u) == 0x7F800000u && (floatBitsToUint({right}) & 0x007FFFFFu) != 0u)";
                AppendLine($"{prefix}{target} = ({LIsNaN} || {RIsNaN} || ({left} {op} {right}));");
            }
            else if (isNativeFloatEqualLike)
            {
                string LIsNaN = $"((floatBitsToUint({left}) & 0x7F800000u) == 0x7F800000u && (floatBitsToUint({left}) & 0x007FFFFFu) != 0u)";
                string RIsNaN = $"((floatBitsToUint({right}) & 0x7F800000u) == 0x7F800000u && (floatBitsToUint({right}) & 0x007FFFFFu) != 0u)";
                if (value.Kind == CompareKind.Equal)
                    AppendLine($"{prefix}{target} = (!({LIsNaN}) && !({RIsNaN}) && ({left} == {right}));");
                else
                    AppendLine($"{prefix}{target} = ({LIsNaN} || {RIsNaN} || ({left} != {right}));");
            }
            else
            {
                // For unsigned integer comparisons (`uint <= uintConst` etc.),
                // cast operands to uint so GLSL ES 3.0 uses unsigned semantics.
                // ILGPU's IR represents both signed and unsigned ints as
                // BasicValueType.Int32 with `IsUnsignedOrUnordered` on the
                // CompareValue node; the GLSLTypeGenerator maps Int32 → "int"
                // by default. Without this cast, `state.Rng <= 0x800000u`
                // evaluates as signed and Tuvok's libopus Normalize loop ran
                // to its safety cap on WebGL (rng=0x80000000 signed = -2147483648
                // <= 0x800000). Surfaced 2026-05-04 by Tests23.UintCompareInLoop.
                string rightType = TypeGenerator[value.Right.Type];
                bool isIntegerType = (leftType == "int" || leftType == "uint")
                    && (rightType == "int" || rightType == "uint");
                if (value.IsUnsignedOrUnordered && isIntegerType
                    && value.Kind != CompareKind.Equal && value.Kind != CompareKind.NotEqual)
                {
                    AppendLine($"{prefix}{target} = uint({left}) {op} uint({right});");
                }
                else
                {
                    AppendLine($"{prefix}{target} = {left} {op} {right};");
                }
            }
        }



        public override void GenerateCode(ConvertValue value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            EmitHoistedOrTypedAssignment(value, target, BuildConvertExpression(value, source));
        }

        #endregion

        #region Helpers

        private static string GetArithmeticOp(BinaryArithmeticKind kind) => kind switch
        {
            BinaryArithmeticKind.Add => "+",
            BinaryArithmeticKind.Sub => "-",
            BinaryArithmeticKind.Mul => "*",
            BinaryArithmeticKind.Div => "/",
            BinaryArithmeticKind.Rem => "%",
            BinaryArithmeticKind.And => "&",
            BinaryArithmeticKind.Or => "|",
            BinaryArithmeticKind.Xor => "^",
            BinaryArithmeticKind.Shl => "<<",
            BinaryArithmeticKind.Shr => ">>",
            _ => "+"
        };

        private static string GetCompareOp(CompareKind kind) => kind switch
        {
            CompareKind.Equal => "==",
            CompareKind.NotEqual => "!=",
            CompareKind.LessThan => "<",
            CompareKind.LessEqual => "<=",
            CompareKind.GreaterThan => ">",
            CompareKind.GreaterEqual => ">=",
            _ => "=="
        };

        private static void IsMultiDim(TypeNode type, out bool isMultiDim, out bool isView,
            out bool is1DView, out bool is2DView, out bool is3DView)
        {
            is1DView = false;
            is2DView = false;
            is3DView = false;
            isMultiDim = false;
            isView = false;

            // 1. Direct type check: ViewType is a 1D view
            if (type is ViewType)
            {
                isView = true;
                is1DView = true;
                return;
            }

            string typeName = type.ToString();

            // 2. Structural check: ArrayView2D/3D are StructureType wrappers around a ViewType
            //    Port from the WGSL backend's proven detection logic
            //
            // 2026-05-04 fix: ONLY set `isView=true` when the field count matches one of
            // the known ArrayView shapes (3/4/6 flattened fields). For multi-view container
            // structs (e.g., ManyIntViewsStruct with 12 ArrayView<int>, Tuvok's
            // VorbisPacketDecodeStaticInputs with 38), NumFields exceeds those and the
            // struct is NOT a single view — the dispatcher must treat it as a scalar
            // and serialize each view-ptr to its own field offset (same as the Wasm
            // IsViewType fix). Pre-fix, isView=true unconditionally on any struct with
            // a leading view-typed field, which made the WebGL dispatcher route
            // multi-view containers through the single-view path and lose 11 of 12
            // buffer registrations.
            if (type is StructureType st)
            {
                // Check if first flattened field is a ViewType or its string contains "View"
                if (st.NumFields > 0 && (st.Fields[0] is ViewType || st.Fields[0] is PointerType || st.Fields[0].ToString().Contains("View")))
                {
                    // Distinguish 1D/2D/3D by flattened field count:
                    //   1D ArrayView<T> = 3 fields (pointer, index, length) but 1D is ViewType not StructureType
                    //   2D ArrayView2D<T> = 4 fields (pointer, index, length, stride)
                    //   3D ArrayView3D<T> = 6 fields (pointer, index, length, strideX, strideY, strideZ)
                    if (st.NumFields == 6)
                    {
                        if (!IsTensorViewLikeBodyStruct(st))
                        {
                            isView = true;
                            is3DView = true;
                            isMultiDim = true;
                        }
                    }
                    else if (st.NumFields == 4)
                    {
                        isView = true;
                        is2DView = true;
                        isMultiDim = true;
                    }
                    else if (st.NumFields == 3)
                    {
                        isView = true;
                        is1DView = true;
                        isMultiDim = false;
                    }
                    // NumFields outside {3, 4, 6}: NOT a single-view wrapper —
                    // multi-view container struct. isView stays false; the
                    // dispatcher routes it through the scalar-struct path.
                }
            }

            // 3. Fallback: string check (covers any edge cases)
            if (!isView && typeName.Contains("ArrayView"))
            {
                isView = true;
                if (typeName.Contains("2D") || typeName.Contains("3D")) isMultiDim = true;
                if (typeName.Contains("3D")) is3DView = true;
                else if (typeName.Contains("2D")) is2DView = true;
                else is1DView = true;
            }
        }

        private global::ILGPU.IR.Values.Parameter? ResolveToParameter(Value value, HashSet<Value>? visitedPhis = null)
        {
            if (value is global::ILGPU.IR.Values.Parameter p)
            {
                if (_inlineParamAliasesGL.TryGetValue(p, out var aliased)
                    && aliased.Resolve() is global::ILGPU.IR.Values.Parameter kernelParam)
                {
                    return kernelParam;
                }

                return p;
            }

            if (value is GetField gf) return ResolveToParameter(gf.ObjectValue, visitedPhis);
            if (value is global::ILGPU.IR.Values.Load load) return ResolveToParameter(load.Source, visitedPhis);
            if (value is LoadElementAddress lea) return ResolveToParameter(lea.Source, visitedPhis);
            if (value is LoadFieldAddress lfa) return ResolveToParameter(lfa.Source, visitedPhis);
            // NewView creates a view from a pointer — trace through to the source.
            // Without this, `view.Length` on an ArrayView1D parameter fails to resolve
            // to its kernel parameter (since BaseView access lowers through NewView)
            // and the GLSL codegen falls back to emitting 0 for the length, which
            // silently breaks every runtime bounds check (`idx < view.Length`) — the
            // gather/scatter/anything-with-bounds-check then returns the typed default.
            if (value is NewView nv) return ResolveToParameter(nv.Pointer, visitedPhis);
            // AddressSpaceCast changes address space — trace through.
            if (value is AddressSpaceCast asc) return ResolveToParameter(asc.Value, visitedPhis);
            // SubViewValue creates a sub-range — trace the source view.
            if (value is SubViewValue sv) return ResolveToParameter(sv.Source, visitedPhis);
            // AsAligned/AlignTo are compile-time alignment hints — trace through to the source view
            // (else `view.AsAligned16()[i]`'s LEA never resolves to its param and falls to the
            // generic-LEA fallback that emits invalid GLSL for a struct-element load).
            if (value is global::ILGPU.IR.Values.BaseAlignOperationValue align) return ResolveToParameter(align.Source, visitedPhis);
            // ConvertValue (pointer/view casts) — trace through.
            if (value is ConvertValue cv) return ResolveToParameter(cv.Value, visitedPhis);
            if (value is PhiValue phi)
            {
                // a loop-carried view phi reaches itself (directly or through other phis): visit each phi once
                visitedPhis ??= new HashSet<Value>();
                if (!visitedPhis.Add(phi)) return null;
                for (int i = 0; i < phi.Count; i++)
                {
                    var result = ResolveToParameter(phi[i], visitedPhis);
                    if (result != null) return result;
                }
            }
            return null;
        }

        #endregion
    }

    #region Supporting Types

    /// <summary>How a WebGL kernel parameter is passed to the shader.</summary>
    public enum KernelParamKind
    {
        /// <summary>An ArrayView, read through a sampler texture.</summary>
        Buffer,
        /// <summary>A scalar or struct value passed as a uniform.</summary>
        Scalar,
        /// <summary>The stride uniform array of a 2D/3D view.</summary>
        Stride,
        /// <summary>An emulated double passed as two uint uniforms (<c>_lo</c>, <c>_hi</c>).</summary>
        EmulatedF64,
        /// <summary>An emulated long/ulong passed as two uint uniforms (<c>_lo</c>, <c>_hi</c>).</summary>
        EmulatedI64
    }

    /// <summary>
    /// Per-field metadata for a body-struct kernel parameter. Produced by the
    /// codegen pass for every ArrayView field of a body struct; consumed by
    /// WebGLAccelerator at dispatch time to decompose the user's body-struct arg
    /// into per-field buffer_ref dispatch entries.
    /// </summary>
    public class BodyStructBindingEntry
    {
        /// <summary>The IR parameter index of the body struct itself (e.g. 1).</summary>
        public int ParamIndex { get; set; }
        /// <summary>The IR field index within the body-struct type. May not match the
        /// C# field index when the IR flattens ArrayView1D wrappers into multiple
        /// IR fields. Use ClrFieldIndex for host-side reflection lookup.</summary>
        public int FieldIndex { get; set; }
        /// <summary>The C# field index within the user struct (in declaration order).
        /// Used by host-side WebGLAccelerator to walk reflection.GetFields() in order.</summary>
        public int ClrFieldIndex { get; set; }
        /// <summary>The synthetic param index = (ParamIndex + 1) * 1000 + FieldIndex.</summary>
        public int SyntheticParamIndex { get; set; }
        /// <summary>The GLSL sampler uniform name (e.g. "u_param2_f0") when IsView.</summary>
        public string BindingName { get; set; } = "";
        /// <summary>The GLSL element type (int / uint / float).</summary>
        public string GlslElementType { get; set; } = "int";
        /// <summary>True when this field is an ArrayView (gets its own sampler binding).</summary>
        public bool IsView { get; set; }
        /// <summary>True when this field is a primitive scalar (passed via uniform).</summary>
        public bool IsScalar { get; set; }
        /// <summary>1 for byte, 2 for short/Half, 0 for full-word.</summary>
        public int SubWordElemSize { get; set; }
        /// <summary>True when the sub-word field is unsigned (byte/ushort).</summary>
        public bool IsUnsignedSubWord { get; set; }
        /// <summary>True when the sub-word field is Float16-emulated.</summary>
        public bool IsFloat16 { get; set; }
        /// <summary>True when the sub-word field is bfloat16-emulated.</summary>
        public bool IsBFloat16 { get; set; }
        /// <summary>True when the kernel writes to this field (needs TF varying).</summary>
        public bool IsOutputBuffer { get; set; }
        /// <summary>The C# field name from the user's body struct (debug clarity).</summary>
        public string ClrFieldName { get; set; } = "";
    }

    /// <summary>
    /// Describes how one WebGL kernel parameter is bound (sampler, uniform, stride uniform or lo/hi uint pair),
    /// produced by the kernel code generator and read by WebGLAccelerator at dispatch time.
    /// </summary>
    public readonly struct KernelParameterBinding
    {
        /// <summary>The kernel parameter index.</summary>
        public int ParamIndex { get; }
        /// <summary>The binding's sequential index among the kernel's bindings.</summary>
        public int BindingIndex { get; }
        /// <summary>How the parameter is passed.</summary>
        public KernelParamKind Kind { get; }
        /// <summary>The GLSL type of the uniform or of the buffer elements.</summary>
        public string GlslType { get; }
        /// <summary>For struct element buffers: number of flattened scalar fields per element. 0 for non-struct.</summary>
        public int StructFieldCount { get; }

        /// <summary>Creates the binding description.</summary>
        /// <param name="paramIndex">See <see cref="ParamIndex"/>.</param>
        /// <param name="bindingIndex">See <see cref="BindingIndex"/>.</param>
        /// <param name="kind">See <see cref="Kind"/>.</param>
        /// <param name="glslType">See <see cref="GlslType"/>.</param>
        /// <param name="structFieldCount">See <see cref="StructFieldCount"/>.</param>
        public KernelParameterBinding(int paramIndex, int bindingIndex, KernelParamKind kind, string glslType, int structFieldCount = 0)
        {
            ParamIndex = paramIndex;
            BindingIndex = bindingIndex;
            Kind = kind;
            GlslType = glslType;
            StructFieldCount = structFieldCount;
        }
    }

    /// <summary>
    /// Describes one Transform Feedback output varying of a WebGL kernel: which kernel parameter (buffer) it writes
    /// and how the GL worker maps captured per-vertex values back into that buffer.
    /// </summary>
    public class OutputVaryingInfo
    {
        /// <summary>The kernel parameter index of the output buffer (a synthetic index for body-struct fields).</summary>
        public int ParamIndex { get; }
        /// <summary>The varying's position in the Transform Feedback varyings list.</summary>
        public int OutputIndex { get; }
        /// <summary>The GLSL name of the <c>out</c> varying.</summary>
        public string VaryingName { get; }
        /// <summary>The GLSL type of the varying.</summary>
        public string GlslType { get; }
        /// <summary>True if this varying is one half of an emulated 64-bit value (lo or hi).</summary>
        public bool IsEmulated { get; }
        /// <summary>For emulated varyings: "lo" or "hi". Null for normal varyings.</summary>
        public string? EmulatedSuffix { get; }
        /// <summary>For struct field varyings: the field index within the struct. -1 for non-struct.</summary>
        public int FieldIndex { get; }

        /// <summary>For multi-store buffers: the slot index (0-based). -1 for single-store.</summary>
        public int StoreSlot { get; }
        /// <summary>For multi-store buffers: total number of stores per vertex. 1 for single-store.</summary>
        public int StoreCount { get; }
        /// <summary>
        /// True when this varying emits an atomic vote (increment amount per thread).
        /// The JS worker sums all per-vertex values and adds the total to the buffer element,
        /// instead of writing each vertex's value to its own sequential slot.
        /// </summary>
        public bool IsAtomicVote { get; }

        /// <summary>For struct field varyings: the field's byte offset inside one element (ILGPU layout, padding included). -1 otherwise.</summary>
        public int FieldByteOffset { get; init; } = -1;
        /// <summary>For struct field varyings: the field's size in bytes (8 for an emulated 64-bit field's lo/hi pair).</summary>
        public int FieldByteSize { get; init; }
        /// <summary>For struct field varyings: the size in bytes of one struct element.</summary>
        public int StructByteSize { get; init; }

        /// <summary>
        /// True for a store-address varying (a store group's base element, or a stored-mask word): it is captured
        /// with the outputs but is not itself a buffer output (see Plans/webgl-store-addresses-2026-10-26.md).
        /// </summary>
        public bool IsStoreMeta { get; init; }
        /// <summary>The constant part of this store site's element address: the value lands at base + this.</summary>
        public int SiteConst { get; set; }
        /// <summary>Output index of this site's group base varying (-1 = none: the vertex's own element).</summary>
        public int BaseOutputIndex { get; set; } = -1;
        /// <summary>Output index of the stored-mask word that holds this site's bit.</summary>
        public int MaskOutputIndex { get; set; } = -1;
        /// <summary>This site's bit in its stored-mask word (set when the site stored in that vertex).</summary>
        public int MaskBit { get; set; }

        /// <summary>Creates the varying description.</summary>
        /// <param name="paramIndex">See <see cref="ParamIndex"/>.</param>
        /// <param name="outputIndex">See <see cref="OutputIndex"/>.</param>
        /// <param name="varyingName">See <see cref="VaryingName"/>.</param>
        /// <param name="glslType">See <see cref="GlslType"/>.</param>
        /// <param name="isEmulated">See <see cref="IsEmulated"/>.</param>
        /// <param name="emulatedSuffix">See <see cref="EmulatedSuffix"/>.</param>
        /// <param name="fieldIndex">See <see cref="FieldIndex"/>.</param>
        /// <param name="storeSlot">See <see cref="StoreSlot"/>.</param>
        /// <param name="storeCount">See <see cref="StoreCount"/>.</param>
        /// <param name="isAtomicVote">See <see cref="IsAtomicVote"/>.</param>
        public OutputVaryingInfo(int paramIndex, int outputIndex, string varyingName, string glslType,
            bool isEmulated = false, string? emulatedSuffix = null, int fieldIndex = -1,
            int storeSlot = -1, int storeCount = 1, bool isAtomicVote = false)
        {
            ParamIndex = paramIndex;
            OutputIndex = outputIndex;
            VaryingName = varyingName;
            GlslType = glslType;
            IsEmulated = isEmulated;
            EmulatedSuffix = emulatedSuffix;
            FieldIndex = fieldIndex;
            StoreSlot = storeSlot;
            StoreCount = storeCount;
            IsAtomicVote = isAtomicVote;
        }
    }

    #endregion
}
