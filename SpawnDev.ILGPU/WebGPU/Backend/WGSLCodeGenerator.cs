using System.Diagnostics.CodeAnalysis;
// ---------------------------------------------------------------------------------------
//                                 SpawnDev.ILGPU.WebGPU
//                        Copyright (c) 2024 SpawnDev Project
//
// File: WGSLCodeGenerator.cs
//
// Base WGSL code generator implementing IBackendCodeGenerator for WebGPU backend.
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
using System.Reflection;
using System.Text;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// Base class for WGSL code generation. Generates WGSL compute shader source
    /// from ILGPU IR values by implementing the IBackendCodeGenerator interface.
    /// </summary>
    public abstract partial class WGSLCodeGenerator : IBackendCodeGenerator<StringBuilder>
    {
        #region Pre-compiled Regex Patterns

        // Let-to-var hoisting pattern for switch/case block scope fix
        private static readonly System.Text.RegularExpressions.Regex s_letHoistPattern =
            new(@"^(\s*)let\s+(v_\d+)\s*=\s*(.+);",
                System.Text.RegularExpressions.RegexOptions.Multiline | System.Text.RegularExpressions.RegexOptions.Compiled);

        /// <summary>Checks if string is all word characters (letters, digits, underscore). Empty returns false.</summary>
        protected static bool IsAllWordChars(string s)
        {
            if (s.Length == 0) return false;
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (!char.IsLetterOrDigit(c) && c != '_') return false;
            }
            return true;
        }

        /// <summary>Checks if string matches pattern &amp;\w+ (ampersand followed by word chars only).</summary>
        protected static bool IsAmpersandWordChars(string s)
        {
            return s.Length > 1 && s[0] == '&' && IsAllWordChars(s.AsSpan(1));
        }

        private static bool IsAllWordChars(ReadOnlySpan<char> s)
        {
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (!char.IsLetterOrDigit(c) && c != '_') return false;
            }
            return s.Length > 0;
        }

        #endregion

        #region Nested Types

        /// <summary>
        /// Generation arguments for WGSL code generator construction.
        /// </summary>
        public readonly struct GeneratorArgs
        {
            /// <summary>
            /// Creates new generator args.
            /// </summary>
            public GeneratorArgs(
                WebGPUBackend backend,
                WGSLTypeGenerator typeGenerator,
                EntryPoint entryPoint,
                AllocaKindInformation sharedAllocations,
                AllocaKindInformation dynamicSharedAllocations,
                int? maxWorkgroupSize = null)
            {
                Backend = backend;
                TypeGenerator = typeGenerator;
                EntryPoint = entryPoint;
                SharedAllocations = sharedAllocations;
                DynamicSharedAllocations = dynamicSharedAllocations;
                MaxWorkgroupSize = maxWorkgroupSize;
                DynamicSharedOverrides = new List<DynamicSharedOverrideInfo>();
                ScalarPackingManifest = new List<ScalarPackingEntry>();
                HelperMethods = new Dictionary<Method, Allocas>();
                NonInlineMethods = new List<Method>();

                // Create SharedMemoryResolver with deterministic names from backend context.
                // This MUST happen before helper function generators run (which is
                // before the kernel generator), so both can use the same names.
                SharedMemoryResolver = new SharedMemoryResolver(sharedAllocations, typeGenerator, backend.ScalarBackedVec4Shared);
            }

            /// <summary>The parent backend.</summary>
            public WebGPUBackend Backend { get; }

            /// <summary>The type generator.</summary>
            public WGSLTypeGenerator TypeGenerator { get; }

            /// <summary>The kernel entry point.</summary>
            public EntryPoint EntryPoint { get; }

            /// <summary>Shared memory allocations.</summary>
            public AllocaKindInformation SharedAllocations { get; }

            /// <summary>Dynamic shared memory allocations.</summary>
            public AllocaKindInformation DynamicSharedAllocations { get; }

            /// <summary>
            /// The maximum workgroup size for this kernel, derived from KernelSpecialization.
            /// When set, this overrides the hardcoded default workgroup sizes (64 for 1D, etc.)
            /// to match the actual group dimension used during kernel compilation.
            /// This is critical for explicitly grouped kernels where SpecializedValue&lt;int&gt;(groupDim)
            /// triggers recompilation with a specific group size that must match @workgroup_size.
            /// </summary>
            public int? MaxWorkgroupSize { get; }

            /// <summary>
            /// Populated by the kernel code generator during GenerateHeader() with
            /// the WGSL override constant names for dynamic shared memory.
            /// </summary>
            public List<DynamicSharedOverrideInfo> DynamicSharedOverrides { get; }

            /// <summary>
            /// Populated by the kernel code generator during GenerateHeader() with
            /// the scalar parameter packing layout for this kernel.
            /// </summary>
            public List<ScalarPackingEntry> ScalarPackingManifest { get; }

            /// <summary>
            /// Populated by the kernel code generator at the end of GenerateHeader() with
            /// the total number of @group(0) bindings emitted. Used at runtime to validate
            /// that the bind group entry count matches the WGSL layout. List with 1 element (mutable in readonly struct).
            /// </summary>
            public List<int> ExpectedBindingCountHolder { get; } = new() { 0 };

            /// <summary>
            /// The opaque zero (<see cref="FunctionArrayIndex"/>): [0] is set to 1 (Interlocked - the generators run in
            /// parallel) when any body indexes a function-scope array at a non-constant index; [1] is the
            /// <c>_scalar_params</c> slot holding the zero, assigned by the kernel's GenerateHeader (-1 if none).
            /// </summary>
            public int[] OpaqueZero { get; } = new int[] { 0, -1 };

            /// <summary>
            /// Spinlock-companion-buffer keys for i64/f64 Min/Max/Exchange atomics.
            /// Key: (ParamIdx, FieldIdx). FieldIdx=-1 for direct view params;
            /// FieldIdx>=0 for body-struct view fields. Populated during ScanForAtomicUsage,
            /// used by dispatch to allocate lock buffers (one per key, in OrderBy order).
            /// </summary>
            public HashSet<(int ParamIdx, int FieldIdx)> I64SpinlockParamIndices { get; } = new();

            /// <summary>
            /// Populated by the kernel code generator during GenerateHeader() with the
            /// coalesce-group manifest (body-struct ArrayView fields that share a binding).
            /// Empty when no coalescing was needed.
            /// </summary>
            public List<CoalesceGroupEntry> CoalesceManifest { get; } = new();

            /// <summary>
            /// Manages shared memory allocation, matching, and WGSL emission.
            /// Replaces the previous SharedMemoryVarNames dictionary with a proper
            /// encapsulation of the two-pass matching logic.
            /// </summary>
            public SharedMemoryResolver SharedMemoryResolver { get; }

            /// <summary>
            /// Maps shared memory Alloca IR values to their module-scope WGSL variable names
            /// and full declarations. Delegates to SharedMemoryResolver.Entries for backward
            /// compatibility during the transition.
            /// </summary>
            public Dictionary<Value, (string Name, string Declaration)> SharedMemoryVarNames =>
                SharedMemoryResolver.Entries;

            /// <summary>
            /// Maps helper methods to their allocas for inlining at call sites.
            /// Populated by WebGPUBackend.CreateFunctionCodeGenerator() for methods
            /// flagged Inline. Methods without Inline (e.g. NoInlining) go into
            /// NonInlineMethods instead.
            /// </summary>
            public Dictionary<Method, Allocas> HelperMethods { get; }

            /// <summary>
            /// Methods emitted as standalone WGSL `fn` definitions (NoInlining or
            /// Inliner-rejected). Populated by WebGPUBackend.CreateFunctionCodeGenerator().
            /// Used by SetEmulationFlags / ScanForSubgroupAndBroadcastUsage so they see
            /// 64-bit ops, barriers, and broadcasts that live in non-inlined helpers
            /// (otherwise their emulation library / subgroup feature flags miss them
            /// and the emitted WGSL calls i64_ge / i64_eq with no definitions —
            /// rc.16 fn-def codegen Bug D follow-up, 2026-05-05).
            /// </summary>
            public List<Method> NonInlineMethods { get; }

            /// <summary>
            /// The allocas of every non-kernel method (inline helpers and standalone fns). The kernel generator emits a
            /// view-taking helper itself, once per binding tuple (WGSLKernelFunctionGenerator.TryEmitMonomorphizedHelperCall),
            /// and declares its local allocations from here. Populated by WebGPUBackend.CreateFunctionCodeGenerator().
            /// </summary>
            public Dictionary<Method, Allocas> FunctionAllocas { get; } = new();

            /// <summary>
            /// Tracks emulated i64/u64 constant values used during body generation.
            /// Maps (lo, hi) u32 pairs to module-scope const names (e.g., _c_i64_0).
            /// Populated by GenerateCode(PrimitiveValue), consumed by GenerateHeader()
            /// to emit const declarations. Shared across kernel and helper generators.
            /// </summary>
            public Dictionary<(uint Lo, uint Hi), string> I64Constants { get; } = new();

            /// <summary>
            /// Per-helper-method, per-parameter-index OBSERVED address space at call sites.
            /// Populated by WGSLKernelFunctionGenerator's pre-body scan of MethodCall nodes
            /// (kernel constructor, runs sequentially before parallel GenerateCode). Consumed
            /// by WGSLFunctionGenerator.GetWgslViewParamType to override the WGSL storage
            /// class for ViewType params — necessary because ILGPU's IR doesn't propagate
            /// `AddressSpace.Shared` into helper parameter types at our optimization level.
            /// (Bug D phase 7, 2026-05-05.)
            /// </summary>
            public Dictionary<(Method method, int paramIdx), MemoryAddressSpace> HelperParamAddressSpaces { get; } = new();

            /// <summary>
            /// Per-helper-method, per-parameter-index COALESCE membership info. Populated by
            /// WGSLKernelFunctionGenerator's pre-body scan of MethodCall nodes when an arg
            /// resolves to a kernel parameter that's a member of a direct-param coalesce
            /// group (`_directParamCoalesceMembership`). Consumed by WGSLFunctionGenerator
            /// at signature emit + LEA emit time.
            ///
            /// The fix: when N coalesced ArrayView params are passed positionally to a
            /// NoInlining helper, each "let v_X = &amp;leader_binding;" alias points to the
            /// SAME WGSL ptr — Tint rejects with "invalid aliased pointer argument" or
            /// (more subtly) the helper reads from the same slot N times because the
            /// kernel-side per-member offset isn't passed across the call.
            ///
            /// Fix shape: helper signature collapses N coalesced same-group args into 1
            /// LEADER ptr + N i32 offset args. The kernel call site emits the leader ptr
            /// ONCE and the per-arg offset values per member. The helper's LEA on each
            /// coalesced param uses `&amp;(*leaderPtr)[offsetArg + idxExpr]` instead of
            /// `&amp;(*p_X)[idxExpr]`. (Local.15+ helper-sig coalesce-aware emit, 2026-05-05.)
            /// </summary>
            public Dictionary<(Method method, int paramIdx), HelperParamCoalesceEntry> HelperParamCoalesceInfo { get; } = new();
        }

        /// <summary>
        /// Coalesce metadata for a single helper parameter index. See
        /// <see cref="GeneratorArgs.HelperParamCoalesceInfo"/>.
        /// </summary>
        public class HelperParamCoalesceEntry
        {
            /// <summary>Group key — same for all params that share a coalesced leader binding.</summary>
            public string GroupKey { get; set; } = string.Empty;
            /// <summary>Leader binding name in the kernel (e.g. "param_direct_swi8_coalesced").</summary>
            public string LeaderBindingName { get; set; } = string.Empty;
            /// <summary>Leader binding's WGSL element type (e.g. "atomic&lt;u32&gt;").</summary>
            public string LeaderBindingWgslElementType { get; set; } = string.Empty;
            /// <summary>True when this param is the FIRST member of its group (gets the leader ptr arg).</summary>
            public bool IsLeader { get; set; }
            /// <summary>Per-member offset scalar slot in `_scalar_params`. The kernel call site emits the offset value from this slot.</summary>
            public int OffsetScalarSlot { get; set; }
            /// <summary>True when the coalesced group is sub-word (atomic&lt;u32&gt; backing). Affects Load codegen.</summary>
            public bool IsSubWord { get; set; }
            /// <summary>Sub-word element byte size (1 or 2). Used by Load codegen for atomic shift/mask.</summary>
            public int SubWordElementByteSize { get; set; }
        }

        /// <summary>
        /// Represents a variable in WGSL code.
        /// </summary>
        /// <summary>
        /// Represents a variable in WGSL code.
        /// </summary>
        public class Variable
        {
            /// <summary>Creates a variable.</summary>
            /// <param name="name">The WGSL identifier.</param>
            /// <param name="type">The WGSL type name.</param>
            public Variable(string name, string type)
            {
                Name = name;
                Type = type;
            }

            /// <summary>The WGSL identifier.</summary>
            public string Name { get; }
            /// <summary>The WGSL type name (for example <c>i32</c>, <c>vec2&lt;u32&gt;</c>).</summary>
            public string Type { get; }

            /// <summary>Returns <see cref="Name"/>.</summary>
            /// <returns>The variable name.</returns>
            public override string ToString() => Name;
        }

        #endregion

        #region Instance

        /// <summary>Counter for unique <c>v_N</c> variable names.</summary>
        protected int varCounter = 0;
        /// <summary>Counter for unique label names.</summary>
        protected int labelCounter = 0;
        /// <summary>Maps IR values to their WGSL variables.</summary>
        protected readonly Dictionary<Value, Variable> valueVariables = new();
        private readonly Dictionary<BasicBlock, string> blockLabels = new();
        /// <summary>The generator arguments this generator was created with.</summary>
        protected readonly GeneratorArgs _baseArgs;

        // Local array support (NewArray + LoadArrayElementAddress)
        /// <summary>Maps an Alloca/NewArray variable name to its WGSL local array name.</summary>
        protected readonly Dictionary<string, string> _allocaArrayNames = new();
        /// <summary>Counter for unique local array names.</summary>
        protected int _localArrayCounter = 0;

        // Track local alloca variable names (declared as WGSL 'var', NOT pointers).
        // Store/Load/LoadFieldAddress must NOT use pointer dereference (*) on these.
        /// <summary>Names of local allocas declared as WGSL <c>var</c> (not pointers), which must not be dereferenced.</summary>
        protected readonly HashSet<string> _localAllocaVarNames = new();

        // Flag to tracking if we are generating code within the state machine loop
        /// <summary>True while emitting code inside the block state machine.</summary>
        protected bool IsStateMachineActive { get; set; } = false;

        /// <summary>
        /// The state machine is FORWARD-ONLY: every branch targets a later block, so one pass of
        /// <c>if (current_block == k)</c> blocks in order runs the method - no <c>loop</c>, no
        /// <c>continue</c>. D3D's FXC (Chrome's WebGPU/WebGL shader compiler on Windows) cannot
        /// fold or cheaply compile a <c>loop { switch }</c> it inlines at every call site: a
        /// 19-op [NoInlining] helper called 19 times took over 10 minutes (the GPU watchdog
        /// killed the device); forward-only, 0.94 s.
        /// </summary>
        protected bool IsForwardStateMachine { get; set; } = false;

        /// <summary>Ends a state-machine block after it set <c>current_block</c>.</summary>
        private void EmitStateMachineContinue()
        {
            if (!IsForwardStateMachine)
                AppendLine("continue;");
        }

        /// <summary>
        /// Set by <see cref="GenerateCode(FloatAsIntCast)"/> or
        /// <see cref="GenerateCode(IntAsFloatCast)"/> when the emulated-Half
        /// round-trip path emits <c>_f32_to_f16</c> or <c>_f16_to_f32</c>.
        /// Read by <c>WGSLKernelFunctionGenerator.GenerateHeader</c> to include
        /// the F16 helpers in the emulation library even when no kernel parameter
        /// was registered as a sub-word Float16 (e.g. kernels that operate on
        /// <c>RadixSortPair&lt;Half, int&gt;</c> see Half values as struct
        /// fields, not direct Half buffer params - but still need the helpers
        /// for correct bit extraction).
        /// </summary>
        protected bool _kernelReferencesF16Helpers { get; set; } = false;
        /// <summary>Set when emitted code calls the BFloat16 conversion helpers, so the header includes them.</summary>
        protected bool _kernelReferencesBF16Helpers { get; set; } = false;
        /// <summary>Set when emitted code calls the FP8 conversion helpers, so the header includes them.</summary>
        protected bool _kernelReferencesFP8Helpers { get; set; } = false;
        /// <summary>Set when emitted code calls the FP4 conversion helpers, so the header includes them.</summary>
        protected bool _kernelReferencesFP4Helpers { get; set; } = false;

        private StringBuilder prefixBuilder = new StringBuilder();
        private StringBuilder suffixBuilder = new StringBuilder();

        /// <summary>
        /// Constructs a new WGSL code generator.
        /// </summary>
        protected WGSLCodeGenerator(in GeneratorArgs args, Method method, Allocas allocas)
        {
            Backend = args.Backend;
            TypeGenerator = args.TypeGenerator;
            Method = method;
            Allocas = allocas;
            _baseArgs = args;

            Builder = prefixBuilder;
        }

        #endregion

        #region Properties

        /// <summary>The parent backend.</summary>
        public WebGPUBackend Backend { get; }

        /// <summary>The type generator.</summary>
        public WGSLTypeGenerator TypeGenerator { get; }

        /// <summary>The current method being generated.</summary>
        public Method Method { get; }

        /// <summary>All local allocas.</summary>
        public Allocas Allocas { get; }

        /// <summary>The current string builder.</summary>
        public StringBuilder Builder { get; protected set; }

        /// <summary>Builder for variable declarations.</summary>
        public StringBuilder VariableBuilder { get; } = new StringBuilder();

        /// <summary>The current intrinsic provider for code-generation purposes.</summary>
        public global::ILGPU.IR.Intrinsics.IntrinsicImplementationProvider<WGSLIntrinsic.Handler> ImplementationProvider => Backend.IntrinsicProvider;

        /// <summary>Current indentation level.</summary>
        protected int IndentLevel { get; set; } = 0;

        /// <summary>
        /// Returns true if the 'subgroups' WebGPU feature is enabled on the device.
        /// When true, native subgroup intrinsics (subgroupShuffle, subgroup_invocation_id, etc.) are used.
        /// When false, workgroup shared-memory emulation is used instead.
        /// </summary>
        protected bool HasSubgroups => Backend.HasSubgroups;

        /// <summary>
        /// When set to true, the kernel generator emits the group-reduce workgroup variables
        /// (atomic&lt;i32&gt;, atomic&lt;u32&gt;, per-subgroup result array) at module scope.
        /// Set by GenerateGroupAllReduce during body generation so the header knows to include them.
        /// </summary>
        public virtual bool UsesGroupReduce { get; set; } = false;

        /// <summary>
        /// When set to true, the kernel generator emits the warp shuffle emulation shared memory buffer
        /// (_warp_shuffle_buf) at module scope. Set by the Reduce handler when subgroups are unavailable
        /// and a workgroup-level shared-memory reduction is needed.
        /// </summary>
        public virtual bool UsesWarpShuffleEmulation { get; set; } = false;

        #endregion

        #region IBackendCodeGenerator

        /// <summary>
        /// Generates a function declaration header.
        /// </summary>
        public abstract void GenerateHeader(StringBuilder builder);

        /// <summary>
        /// Generates the function body code.
        /// </summary>
        public abstract void GenerateCode();

        /// <summary>
        /// Generates constant declarations (not used for WGSL).
        /// </summary>
        public void GenerateConstants(StringBuilder builder) { }

        /// <summary>
        /// Merges the generated code into the main builder.
        /// </summary>
        public void Merge(StringBuilder builder) => builder.Append(Builder);

        #endregion

        #region Variable Management

        /// <summary>
        /// Allocates a variable for a value.
        /// </summary>
        protected Variable Allocate(Value value)
        {
            var name = $"v_{varCounter++}";
            var type = TypeGenerator[value.Type];
            if (type.StartsWith("ptr<"))
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[DIAG-ALLOCATE] Allocated {name} with ptr type '{type}' for IR value type={value.Type} kind={value.GetType().Name} hash={value.GetHashCode()}");
            var variable = new Variable(name, type);
            valueVariables[value] = variable;
            return variable;
        }

        /// <summary>
        /// Allocates a variable for a type.
        /// </summary>
        protected Variable AllocateType(TypeNode type)
        {
            var name = $"v_{varCounter++}";
            var wgslType = TypeGenerator[type];
            return new Variable(name, wgslType);
        }

        /// <summary>
        /// Gets the variable for a value, allocating if necessary.
        /// </summary>
        public Variable Load(Value value)
        {
            if (!valueVariables.TryGetValue(value, out var variable))
            {
                // CRITICAL: Intercept shared-address-space Alloca values.
                // The Alloca node from backendContext.SharedAllocations (stored in
                // SharedMemoryResolver) may be a DIFFERENT object instance from the one
                // referenced in the function body's IR. We detect shared Alloca values
                // by type and redirect them to the pre-registered module-scope variable.
                if (value is Alloca alloca && alloca.AddressSpace == MemoryAddressSpace.Shared)
                {
                    if (_baseArgs.SharedMemoryResolver.TryResolve(
                        alloca,
                        (name, allocaValue) => valueVariables.Any(kv => kv.Value.Name == name && kv.Key != allocaValue),
                        out var resolvedName))
                    {
                        var wgslType = TypeGenerator[value.Type];
                        var sharedVar = new Variable(resolvedName, wgslType);
                        valueVariables[value] = sharedVar;
                        return sharedVar;
                    }
                }
                variable = Allocate(value);
            }
            return variable;
        }

        /// <summary>Same as <see cref="Load(Value)"/>; used by the intrinsic generators.</summary>
        /// <param name="value">The IR value.</param>
        /// <returns>The bound variable.</returns>
        public Variable LoadIntrinsicValue(Value value) => Load(value);

        /// <summary>
        /// Binds a value to a variable.
        /// </summary>
        protected void Bind(Value value, Variable variable)
        {
            valueVariables[value] = variable;
        }

        /// <summary>Names of variables already declared in the shader source.</summary>
        protected readonly HashSet<string> declaredVariables = new();

        /// <summary>
        /// Declares a variable in the current scope.
        /// </summary>
        protected virtual void Declare(Variable variable)
        {
            if (declaredVariables.Contains(variable.Name)) return;
            declaredVariables.Add(variable.Name);

            // WGSL: pointer types (ptr<workgroup, ...>, ptr<storage, ...>, ptr<function, ...>)
            // are not constructible and cannot be declared with 'var'. Skip declaration — these
            // are bound via 'let' at the point of assignment or come from function parameters.
            if (variable.Type.StartsWith("ptr<"))
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[DIAG-DECLARE] Skipping ptr type declaration for {variable.Name} : {variable.Type}");
                return;
            }

            if (IsStateMachineActive)
            {
                // When in state machine mode, defer declarations to function scope
                // instead of emitting them inside case blocks where they'd be scoped.
                VariableBuilder.Append("    var ");
                VariableBuilder.Append(variable.Name);
                VariableBuilder.Append(" : ");
                VariableBuilder.Append(variable.Type);
                VariableBuilder.AppendLine(";");
            }
            else
            {
                AppendIndent();
                Builder.Append("var ");
                Builder.Append(variable.Name);
                Builder.Append(" : ");
                Builder.Append(variable.Type);
                Builder.AppendLine(";");
            }
        }

        #endregion

        #region Label Management

        /// <summary>
        /// Declares a new label for a block.
        /// </summary>
        protected string DeclareLabel()
        {
            return $"L_{Method.Id}_{labelCounter++}";
        }

        /// <summary>
        /// Gets or creates a label for a block.
        /// </summary>
        protected string GetBlockLabel(BasicBlock block)
        {
            if (!blockLabels.TryGetValue(block, out var label))
            {
                label = DeclareLabel();
                blockLabels[block] = label;
            }
            return label;
        }

        /// <summary>
        /// Marks a label in the output.
        /// </summary>
        protected void MarkLabel(string label)
        {
            // WGSL doesn't have labels like C, use block IDs in switch
        }

        #endregion

        #region Code Emission Helpers

        /// <summary>
        /// Appends indentation to the builder.
        /// </summary>
        protected void AppendIndent()
        {
            for (int i = 0; i < IndentLevel; i++)
                Builder.Append("    ");
        }

        /// <summary>
        /// Increases indentation.
        /// </summary>
        protected void PushIndent() => IndentLevel++;

        /// <summary>
        /// Decreases indentation.
        /// </summary>
        protected void PopIndent() => IndentLevel--;

        /// <summary>
        /// Appends a line with indentation.
        /// </summary>
        protected void AppendLine(string line)
        {
            AppendIndent();
            Builder.AppendLine(line);
        }

        /// <summary>
        /// Appends a line without indentation.
        /// </summary>
        protected void AppendLineRaw(string line)
        {
            Builder.AppendLine(line);
        }

        /// <summary>
        /// Begins a function body.
        /// </summary>
        protected void BeginFunctionBody()
        {
            Builder.AppendLine("{");
            PushIndent();
        }

        /// <summary>
        /// Finishes a function body.
        /// </summary>
        protected void FinishFunctionBody()
        {
            PopIndent();
            Builder.AppendLine("}");
        }

        #endregion

        #region Widening multiply

        /// <summary>
        /// A 64-bit multiply whose operands are BOTH 32-bit values widened to 64 bits (a sign- or zero-extending
        /// conversion of an int, or a constant in that range), as a 32 x 32 -> 64 multiply: <c>i64_mul_i32</c> /
        /// <c>u64_mul_u32</c> (WGSLEmulationLibrary) do four 16-bit partial products where the general <c>u64_mul</c>
        /// adds the two cross products of the high words. The shape of fixed-point transforms: SpawnDev.Codecs' AV1
        /// encode kernel has 368 such products of an int by a cosine constant (2026-11-12). Null when
        /// <paramref name="value"/> is not such a product.
        /// </summary>
        protected string? TryWideningMultiplyExpr(BinaryArithmeticValue value)
        {
            if (!Backend.EnableI64Emulation || value.Kind != BinaryArithmeticKind.Mul
                || value.BasicValueType != BasicValueType.Int64)
                return null;
            var left = value.Left.Resolve();
            var right = value.Right.Resolve();
            if (left is PrimitiveValue && right is PrimitiveValue)
                return null;
            if (WidenedOperandExpr(left, signed: true) is string signedLeft
                && WidenedOperandExpr(right, signed: true) is string signedRight)
                return $"i64_mul_i32({signedLeft}, {signedRight})";
            if (WidenedOperandExpr(left, signed: false) is string unsignedLeft
                && WidenedOperandExpr(right, signed: false) is string unsignedRight)
                return $"u64_mul_u32({unsignedLeft}, {unsignedRight})";
            return null;
        }

        /// <summary>
        /// The 32-bit value a 64-bit multiply operand was widened from, as an i32 (<paramref name="signed"/>) or u32
        /// expression; null when the operand is not a 32-bit value extended that way.
        /// </summary>
        private string? WidenedOperandExpr(Value operand, bool signed)
        {
            if (operand is PrimitiveValue constant)
            {
                if (constant.BasicValueType != BasicValueType.Int64)
                    return null;
                long c = constant.Int64Value;
                if (signed)
                    return c >= int.MinValue && c <= int.MaxValue ? $"i32({c})" : null;
                return c >= 0 && c <= uint.MaxValue ? $"{c}u" : null;
            }
            if (operand is ConvertValue convert
                && convert.BasicValueType == BasicValueType.Int64
                && convert.Value.BasicValueType == BasicValueType.Int32
                && convert.IsSourceUnsigned != signed)
            {
                // The low word of the widened value, not the conversion's source: the widened value is the product's
                // own operand, so it is in scope wherever the product is emitted (its source need not be).
                string widened = Load(convert).ToString();
                return signed ? $"bitcast<i32>({widened}.x)" : $"{widened}.x";
            }
            return null;
        }

        #endregion

        #region IR Traversal

        /// <summary>True while <see cref="SpawnDev.ILGPU.CodeGen.StructuredFlowWriter"/> writes the function: there is no <c>current_block</c> then.</summary>
        private bool _writesStructuredFlow;

        private sealed class HelperFlowTarget : SpawnDev.ILGPU.CodeGen.StructuredFlowTarget
        {
            readonly WGSLCodeGenerator _g;
            public HelperFlowTarget(WGSLCodeGenerator generator) => (_g, generator._writesStructuredFlow) = (generator, true);
            public override StringBuilder Text => _g.Builder;
            public override void Line(string text) => _g.AppendLine(text);
            public override void Indent() => _g.PushIndent();
            public override void Unindent() => _g.PopIndent();
            public override void Block(BasicBlock block) { foreach (var entry in block) _g.GenerateCodeFor(entry.Value); }
            public override void Phis(BasicBlock target, BasicBlock source) => _g.EmitPhiAssignments(source, target);
            public override string Name(Value value) => _g.Load(value).ToString()!;
            public override void Return(ReturnTerminator terminator) => _g.GenerateCode(terminator);
            public override string LoopStart() => "loop {";
            public override string NewFlag()
            {
                string flag = $"sc_{_g._helperFlagCount++}";
                _g.AppendLine($"var {flag} : bool = false;");
                return flag;
            }
        }

        private int _helperFlagCount;

        /// <summary>The blocks of a function as a state machine: for two entries into one loop, which no nesting of ifs and
        /// loops can say.</summary>
        private void GenerateStateMachineBlocks()
        {
            // Forward-only when every edge goes to a later block (an acyclic CFG in block order).
            IsForwardStateMachine = true;
            {
                int index = 0;
                foreach (var block in Method.Blocks)
                {
                    if (block.Terminator is TerminatorValue terminatorValue)
                    {
                        foreach (var target in terminatorValue.Targets)
                        {
                            if (GetBlockIndex(target) <= index)
                                IsForwardStateMachine = false;
                        }
                    }
                    index++;
                }
            }

            AppendLine("var current_block : i32 = 0;");
            if (!IsForwardStateMachine)
            {
                AppendLine("loop {");
                PushIndent();
                AppendLine("switch (current_block) {");
                PushIndent();
            }

            int blockIndex = 0;
            foreach (var block in Method.Blocks)
            {
                AppendLine(IsForwardStateMachine ? $"if (current_block == {blockIndex}) {{" : $"case {blockIndex}: {{");
                PushIndent();

                foreach (var valueEntry in block)
                {
                    GenerateCodeFor(valueEntry.Value);
                }
                // The block's terminator is NOT in the value enumeration (see the single-block
                // path above). It is what advances the state machine - `current_block = N;
                // continue;` / `return;` plus the phi assignments for the edge taken. Without it
                // `current_block` never changes and a multi-block [NoInlining] helper spins in
                // case 0 forever (a loop or an if/else in a helper silently returned 0 on WebGPU).
                if (block.Terminator != null)
                    GenerateCodeFor(block.Terminator);

                PopIndent();
                AppendLine("}");
                blockIndex++;
            }

            if (!IsForwardStateMachine)
            {
                AppendLine("default: { break; }");
                PopIndent();
                AppendLine("}"); // end switch

                AppendLine("if (current_block == -1) { break; }");

                PopIndent();
                AppendLine("}"); // end loop
            }
        }

        /// <summary>
        /// Generates code for all blocks in the method.
        /// </summary>
        protected void GenerateCodeInternal()
        {
            var blocks = Method.Blocks;

            // Setup local allocations
            SetupAllocations(Allocas.LocalAllocations, MemoryAddressSpace.Local);

            bool hasReturnValue = !Method.ReturnType.IsVoidType;
            string returnType = hasReturnValue ? TypeGenerator[Method.ReturnType] : "void";

            // Simple case: single block, no control flow
            if (blocks.Count == 1)
            {
                IsStateMachineActive = false;
                var theBlock = blocks.First();
                foreach (var valueEntry in theBlock)
                {
                    GenerateCodeFor(valueEntry.Value);
                }
                // Emit the block's terminator (e.g. ReturnTerminator). The
                // BasicBlock enumerator yields only the value list and does
                // NOT include the terminator (BasicBlock.cs:241 iterates
                // basicBlock.values; Terminator is stored separately). For
                // single-block methods we must emit it explicitly here, or
                // WGSL falls off the end of the function and a non-void
                // function silently returns 0 (the default). The multi-
                // block path below is safe because it has its own
                // `return _ilgpu_return_val;` safety net at function end.
                if (theBlock.Terminator != null)
                    GenerateCodeFor(theBlock.Terminator);
                return;
            }

            // Multiple blocks: use loop/switch pattern
            IsStateMachineActive = true;

            // Declare return variable if needed
            if (hasReturnValue)
            {
                // Initialize to zero/default to avoid WGSL "variable used before assignment" errors
                // though logic should ensure assignment before exit.
                string zeroVal = returnType.StartsWith("bool") ? "false" : (returnType.StartsWith("f") ? "0.0" : "0");
                if (returnType.StartsWith("vec")) zeroVal = $"{returnType}()"; // zero init vector
                // emu_i64/emu_u64/emu_f64 are type aliases for vec types — use the alias as constructor
                // which automatically matches the correct component count (vec2 or vec4 depending on mode)
                if (returnType == "emu_i64" || returnType == "emu_u64" || returnType == "emu_f64") zeroVal = $"{returnType}()";

                AppendLine($"var _ilgpu_return_val : {returnType} = {zeroVal};");
            }

            // Save position before loop - deferred variable declarations will be inserted here
            int deferredInsertPosition = Builder.Length;

            _writesStructuredFlow = !UniformityAnalyzer.WritesBarrier(Method, HasSubgroups) && SpawnDev.ILGPU.CodeGen.StructuredFlowWriter.TryWrite(Method, new HelperFlowTarget(this));
            if (!_writesStructuredFlow) GenerateStateMachineBlocks();
            _writesStructuredFlow = false;

            // CRITICAL: Post-process to hoist ALL variable declarations to function scope.
            // Some code generators bypass Declare() and write "let v_N = expr;" directly.
            // In WGSL, 'let' inside a 'case' block is scoped to that block, causing
            // "unresolved value" errors when that variable is used in another block.
            // We convert these to assignments and add var declarations at function scope.
            {
                string loopCode = Builder.ToString(deferredInsertPosition, Builder.Length - deferredInsertPosition);
                var hoistedVars = new Dictionary<string, string>(); // name -> inferred type
                string processed = s_letHoistPattern.Replace(loopCode, match =>
                {
                    string indent = match.Groups[1].Value;
                    string varName = match.Groups[2].Value;
                    string expr = match.Groups[3].Value;

                    // Infer type from the expression for the var declaration
                    string inferredType = "bool"; // default for comparisons
                    // Pointer aliases — expressions starting with '&' create references
                    // that can't be declared as 'var'. Handle based on complexity:
                    // - Simple refs (&identifier): hoist to function scope
                    // - Complex refs (&identifier[index]): keep in block (index may be block-local)
                    if (expr.TrimStart().StartsWith("&"))
                    {
                        var trimmed = expr.TrimStart();
                        if (IsAmpersandWordChars(trimmed))
                        {
                            VariableBuilder.AppendLine($"    let {varName} = {trimmed};");
                            return ""; // Remove from case block; hoisted to function scope
                        }
                        // Complex pointer ref — keep as 'let' in the block
                        return match.Value;
                    }
                    else if (expr.Contains("f64_from_f32") || expr.Contains("f64_add") || expr.Contains("f64_sub") || expr.Contains("f64_mul") || expr.Contains("f64_div") ||
                             expr.Contains("f64_neg") || expr.Contains("f64_from_ieee754") || expr.Contains("emu_f64(") ||
                             expr.Contains("f64_abs") || expr.Contains("f64_min") || expr.Contains("f64_max"))
                    {
                        inferredType = "emu_f64"; // vec2<f32> alias
                    }
                    else if (expr.Contains("i64_from_i32") || expr.Contains("u64_from_u32") ||
                             expr.Contains("i64_add") || expr.Contains("i64_sub") || expr.Contains("i64_mul") ||
                             expr.Contains("u64_mul") || expr.Contains("i64_neg") || expr.Contains("i64_abs") ||
                             expr.Contains("i64_div") || expr.Contains("i64_rem") || expr.Contains("u64_div") || expr.Contains("u64_rem") ||
                             expr.Contains("i64_and") || expr.Contains("i64_or") || expr.Contains("i64_xor") ||
                             expr.Contains("i64_shl") || expr.Contains("i64_shr") || expr.Contains("u64_shr") ||
                             expr.Contains("i64_not") || expr.Contains("emu_i64(") || expr.Contains("emu_u64("))
                    {
                        inferredType = "emu_i64"; // vec2<u32> alias
                    }
                    else if (expr.Contains("f64_to_f32") || expr.Contains("f32("))
                    {
                        inferredType = "f32";
                    }
                    else if (expr.Contains("i64_to_i32"))
                    {
                        inferredType = "i32";
                    }
                    else if (expr.Contains("u64_to_u32"))
                    {
                        inferredType = "u32";
                    }
                    else if (expr.Contains("i32("))
                    {
                        inferredType = "i32";
                    }
                    else if (expr.Contains("u32("))
                    {
                        inferredType = "u32";
                    }
                    else
                    {
                        // Try to look up type from valueVariables
                        foreach (var kvp in valueVariables)
                        {
                            if (kvp.Value.Name == varName)
                            {
                                inferredType = kvp.Value.Type;
                                break;
                            }
                        }
                    }

                    // WGSL: pointer types are not constructible and can't be declared as 'var'.
                    // Hoist simple identifier pointers; keep complex expressions in block.
                    if (inferredType.StartsWith("ptr<"))
                    {
                        bool isSimpleIdent = IsAllWordChars(expr.Trim());
                        if (isSimpleIdent)
                        {
                            VariableBuilder.AppendLine($"    let {varName} = {expr.Trim()};");
                            return ""; // Remove from case block; hoisted to function scope
                        }
                        return match.Value; // Keep complex pointer expressions in block
                    }

                    if (!hoistedVars.ContainsKey(varName))
                    {
                        hoistedVars[varName] = inferredType;
                    }

                    // Convert "let v_N = expr;" to "v_N = expr;" (assignment only)
                    return $"{indent}{varName} = {expr};";
                });

                // SECOND PASS: substitute uses of complex-pointer-LEA `let` bindings.
                //
                // The first pass keeps `let v_X = &(*v_Y)[idx];` as block-scoped because the
                // index might reference a block-local variable. But when v_X is dereferenced
                // in a sibling case (`v_R = *v_X;` or `*v_X = v_W;`), Tint reports
                // "unresolved value 'v_X'" — the let died with its case scope.
                //
                // Fix: text-substitute `*v_X` with `(*v_Y)[idx]` everywhere in the helper
                // body, then drop the original let. The substitution is sound because:
                //   - v_Y is either a fn parameter (always visible) or a function-scope alias.
                //   - idx references function-scope hoisted vars (already in VariableBuilder).
                // If a future case introduces an idx that references a block-local var, the
                // resulting WGSL will fail at compile time with a more specific error and we
                // can refine the fix at that point.
                {
                    var ptrLetPattern = new System.Text.RegularExpressions.Regex(
                        @"^\s*let\s+(v_\d+)\s*=\s*&\s*(.+?);\s*$",
                        System.Text.RegularExpressions.RegexOptions.Multiline);

                    var ptrLets = new Dictionary<string, string>(); // varName -> deref expression
                    foreach (System.Text.RegularExpressions.Match m in ptrLetPattern.Matches(processed))
                    {
                        var name = m.Groups[1].Value;
                        var deref = m.Groups[2].Value.Trim();
                        if (!ptrLets.ContainsKey(name))
                            ptrLets[name] = deref;
                    }

                    foreach (var kvp in ptrLets)
                    {
                        string varName = kvp.Key;
                        string derefExpr = kvp.Value;
                        // `*v_X` -> `(<derefExpr>)`. Wrap in parens so subsequent operators
                        // (e.g., `*v_X + 1`) bind correctly. We deliberately leave the
                        // original `let v_X = &expr;` in place — keeps any non-deref use
                        // (e.g., passing v_X as a pointer arg) resolving inside its own case.
                        // Cross-case `*v_X` uses now substitute to the deref expression
                        // directly and no longer depend on the block-scoped let.
                        var derefUsePattern = new System.Text.RegularExpressions.Regex(
                            @"\*" + System.Text.RegularExpressions.Regex.Escape(varName) + @"(?![A-Za-z0-9_])");
                        processed = derefUsePattern.Replace(processed, "(" + derefExpr + ")");
                    }
                }

                // Rebuild the code: replace the loop portion with processed version
                Builder.Remove(deferredInsertPosition, Builder.Length - deferredInsertPosition);
                Builder.Append(processed);

                // Add hoisted var declarations to VariableBuilder
                foreach (var kvp in hoistedVars)
                {
                    VariableBuilder.AppendLine($"    var {kvp.Key} : {kvp.Value};");
                }
            }

            // Insert all deferred variable declarations at the function scope
            // (before the loop). This ensures all variables are accessible from any case block.
            if (VariableBuilder.Length > 0)
            {
                Builder.Insert(deferredInsertPosition, VariableBuilder.ToString());
            }

            // Emit final return
            if (hasReturnValue)
            {
                AppendLine("return _ilgpu_return_val;");
            }
            else
            {
                AppendLine("return;");
            }
        }

        /// <summary>
        /// Gets the block index for control flow.
        /// </summary>
        protected int GetBlockIndex(BasicBlock block)
        {
            int index = 0;
            foreach (var b in Method.Blocks)
            {
                if (b == block) return index;
                index++;
            }
            return -1;
        }

        /// <summary>
        /// Sets up local/shared memory allocations.
        /// </summary>
        protected void SetupAllocations(AllocaKindInformation allocas, MemoryAddressSpace addressSpace)
        {
            foreach (var allocaInfo in allocas)
            {
                var variable = Allocate(allocaInfo.Alloca);
                var elementType = TypeGenerator[allocaInfo.ElementType];

                // Track this variable as a local alloca value type (not a pointer).
                // Store/Load/LoadFieldAddress must NOT dereference these with '*'.
                _localAllocaVarNames.Add(variable.Name);

                // `AllocaKindInformation.IsArray` returns false when ArraySize == 1
                // (it's defined as `ArraySize > 1`), but the IR distinguishes between
                // "scalar local" (Alloca.IsSimpleAllocation) and "array of length 1"
                // (Alloca.IsArrayAllocation with primitive value 1) - the latter is
                // what `LocalMemory.Allocate<T>(1)` produces. Downstream codegen for
                // `LoadArrayElementAddress` always emits `&v[idx]`, which is invalid
                // WGSL when v is a scalar i32 ("cannot index type 'i32'"). Use the
                // IR's IsArrayAllocation to preserve the array shape even at N=1.
                //
                // Additional case: ILGPU IR can scalarize `LocalMemory.Allocate<T>(1)`
                // so that both IsArray and IsArrayAllocation return false (the
                // ArrayLength gets optimized to non-primitive). The signal that
                // distinguishes "user-array, scalarized" from "compiler-scratch
                // scalar" is whether the alloca has a NewView consumer - LocalMemory
                // returns an ArrayView through NewView; compiler-generated scratch
                // (helper out-params, etc.) doesn't. Declare the user-array case
                // as `array<T, 1>` so the existing `&v[idx]` LEA codegen + Store/Load
                // pipelines work without per-call special-casing. Mirrors the
                // GLSL SetupAllocations logic.
                bool hasNewViewConsumer = false;
                foreach (var use in allocaInfo.Alloca.Uses)
                {
                    if (use.Resolve() is global::ILGPU.IR.Values.NewView)
                    {
                        hasNewViewConsumer = true;
                        break;
                    }
                }

                bool emitAsArray =
                    allocaInfo.IsArray
                    || allocaInfo.Alloca.IsArrayAllocation(out _)
                    || hasNewViewConsumer;

                if (emitAsArray)
                {
                    // The WGSL declaration carries the full array type; keep the tracked
                    // variable type in sync so downstream passes that look up variable
                    // types by name (e.g. the missing-declaration RHS-lookup in
                    // WGSLKernelFunctionGenerator) retrieve `array<T, N>` rather than
                    // the default `TypeGenerator[PointerType]` which maps to the element
                    // scalar. Without this, alias values `let v_X = v_alloca;` get
                    // declared as scalar vars and subsequent `&v_X[i]` indexing silently
                    // produces wrong output or undeclared identifiers on WebGL.
                    // Fixes the core 2026-04-24 LocalMemory<int>(64) bug reported by
                    // Tuvok for VP9 iDCT 8x8, and the 2026-04-25
                    // NoHelperOutLikeAllocaTest WGSL "cannot index type 'i32'" bug.
                    var arrayWgslType = $"array<{elementType}, {allocaInfo.ArraySize}>";
                    valueVariables[allocaInfo.Alloca] = new Variable(variable.Name, arrayWgslType);
                    AppendLine($"var {variable.Name} : {arrayWgslType};");
                }
                else
                {
                    AppendLine($"var {variable.Name} : {elementType};");
                }
            }
        }

        #endregion

        #region Value Visitors - Dispatch

        /// <summary>
        /// Generates code for a value using the visitor pattern, then rounds a low-precision arithmetic result to its type.
        /// </summary>
        protected void GenerateCodeFor(Value value)
        {
            int start = Builder.Length;
            GenerateCodeForCore(value);
            RoundLowPrecisionResult(value, start);
        }

        /// <summary>
        /// The WGSL helper pair that rounds an f32 to a low-precision type held in an f32 register (Half without
        /// shader-f16, bf16, FP8, FP4), as <c>{0}</c>-formatted text, or null when the type rounds natively.
        /// </summary>
        internal string? LowPrecisionRoundTrip(BasicValueType type) => type switch
        {
            BasicValueType.Float16 when !Backend.HasShaderF16 => "_f16_to_f32(_f32_to_f16({0}))",
            BasicValueType.BFloat16 => "_bf16_to_f32(_f32_to_bf16({0}))",
            BasicValueType.Float8E4M3 => "_e4m3_to_f32(_f32_to_e4m3({0}))",
            BasicValueType.Float8E5M2 => "_e5m2_to_f32(_f32_to_e5m2({0}))",
            BasicValueType.Float4E2M1 => "_e2m1_to_f32(_f32_to_e2m1({0}))",
            _ => null,
        };

        /// <summary>
        /// Rounds the result of an arithmetic operation (or a call / intrinsic) whose type WGSL holds in an f32 to that
        /// type, in place: the managed operators round each result ((T)((float)a op (float)b)), and without this the
        /// value stayed f32-exact until a store (LowPrecisionArithmetic_HalfAndBFloat16_RoundEachResult).
        /// </summary>
        private void RoundLowPrecisionResult(Value value, int emittedFrom)
        {
            if (value is not (ArithmeticValue or MethodCall))
                return;
            var type = value.BasicValueType;
            var roundTrip = LowPrecisionRoundTrip(type);
            if (roundTrip is null)
                return;
            switch (type)
            {
                case BasicValueType.Float16: _kernelReferencesF16Helpers = true; break;
                case BasicValueType.BFloat16: _kernelReferencesBF16Helpers = true; break;
                case BasicValueType.Float4E2M1: _kernelReferencesFP4Helpers = true; break;
                default: _kernelReferencesFP8Helpers = true; break;
            }
            var target = Load(value);
            // A value the generator declared as a WGSL `let` (not hoisted to a var) cannot be assigned: round inside its
            // declaration instead. "cannot assign to 'let v_50'" on Apple Metal, where Half runs emulated
            // (AlgorithmHalfScanAndReduce_WebGPUEmulatedF16, BrowserStack Mac 2026-12-14).
            if (emittedFrom <= Builder.Length)
            {
                string emitted = Builder.ToString(emittedFrom, Builder.Length - emittedFrom);
                var declaration = System.Text.RegularExpressions.Regex.Match(emitted,
                    @"\blet\s+" + System.Text.RegularExpressions.Regex.Escape(target.ToString()) + @"\s*(?::[^=;]+)?=\s*([^;]+);",
                    System.Text.RegularExpressions.RegexOptions.RightToLeft);
                if (declaration.Success)
                {
                    var expression = declaration.Groups[1];
                    string rounded = string.Format(System.Globalization.CultureInfo.InvariantCulture, roundTrip, expression.Value.Trim());
                    Builder.Remove(emittedFrom + expression.Index, expression.Length);
                    Builder.Insert(emittedFrom + expression.Index, rounded);
                    return;
                }
            }
            AppendLine($"{target} = {string.Format(System.Globalization.CultureInfo.InvariantCulture, roundTrip, target)};");
        }

        private void GenerateCodeForCore(Value value)
        {
            // Every value, void or not, goes to the switch below, which generates it, names it as needing no code, or
            // throws. There is no void-value skip here: the one this had (every void value except terminators, stores,
            // barriers, calls and inline PTX was dropped) was the hole Wasm and WebGL closed too (2026-11-29 / 12-01): a
            // dropped node with an effect compiles to a shader without it. The void values that need no code are explicit
            // cases. (An offline scan of every suite kernel found no value that reached the old skip.)

            // Debug logging to trace instruction generation
            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL] Generating code for: {value.GetType().FullName} - {value}");

            // Handle inaccessible Throw instruction (likely internal)
            // Use Contains("Throw") to be safer
            if (value.GetType().Name.Contains("Throw"))
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL] HANDLING THROW: {value}");
                GenerateThrow(value);
                return;
            }

            // Check for intrinsic implementation
            if (ImplementationProvider.TryGetCodeGenerator(value, out var intrinsicCodeGenerator))
            {
                intrinsicCodeGenerator(Backend, this, value);
                return;
            }

            switch (value)
            {
                // Parameters
                case global::ILGPU.IR.Values.Parameter p:
                    GenerateCode(p);
                    break;

                case global::ILGPU.IR.Values.MethodCall v:
                    GenerateCode(v);
                    break;

                // Arithmetic
                case global::ILGPU.IR.Values.BinaryArithmeticValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.UnaryArithmeticValue v:
                    GenerateUnOp(v);
                    break;
                case global::ILGPU.IR.Values.TernaryArithmeticValue v:
                    GenerateCode(v);
                    break;

                // Comparisons
                case global::ILGPU.IR.Values.CompareValue v:
                    GenerateCode(v);
                    break;

                // Conversions
                case global::ILGPU.IR.Values.ConvertValue v:
                    GenerateCode(v);
                    break;

                // Memory Operations
                case global::ILGPU.IR.Values.Load v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.Store v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LoadElementAddress v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LoadFieldAddress v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.Alloca v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.NewArray v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LoadArrayElementAddress v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.GetArrayLength v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.NewView v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.GetViewLength v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.SubViewValue v:
                    GenerateCode(v);
                    break;

                // Constants
                case global::ILGPU.IR.Values.PrimitiveValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.NullValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.StringValue v:
                    GenerateCode(v);
                    break;

                // Phi
                case global::ILGPU.IR.Values.PhiValue v:
                    GenerateCode(v);
                    break;

                // Structures
                case global::ILGPU.IR.Values.StructureValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.GetField v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.SetField v:
                    GenerateCode(v);
                    break;

                // Device Constants
                case global::ILGPU.IR.Values.GridIndexValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.GroupIndexValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.GridDimensionValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.GroupDimensionValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.WarpSizeValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LaneIdxValue v:
                    GenerateCode(v);
                    break;


                // Control Flow
                case global::ILGPU.IR.Values.ReturnTerminator v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.UnconditionalBranch v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.IfBranch v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.SwitchBranch v:
                    GenerateCode(v);
                    break;



                // Casts
                case global::ILGPU.IR.Values.IntAsPointerCast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.PointerAsIntCast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.PointerCast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.AddressSpaceCast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.FloatAsIntCast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.IntAsFloatCast v:
                    GenerateCode(v);
                    break;


                // Atomics & Barriers
                case global::ILGPU.IR.Values.GenericAtomic v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.AtomicCAS v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.MemoryBarrier v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.Barrier v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.PredicateBarrier v:
                    GenerateCode(v);
                    break;

                // Warp Operations
                case global::ILGPU.IR.Values.Broadcast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.WarpShuffle v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.SubWarpShuffle v:
                    GenerateCode(v);
                    break;

                // Void values that need no code: a debug assertion and a kernel output write (printf-style) have no
                // effect on any value, and WGSL implements neither (their handlers emit nothing).
                case global::ILGPU.IR.Values.DebugAssertOperation v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.WriteToOutput v:
                    GenerateCode(v);
                    break;

                // Other
                case global::ILGPU.IR.Values.Predicate v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.DynamicMemoryLengthValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.AlignTo v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.AsAligned v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.ViewCast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LanguageEmitValue v:
                    GenerateCode(v);
                    break;

                default:
                    throw new NotSupportedException(
                        $"WebGPU backend: unhandled IR value type '{value.GetType().Name}' " +
                        $"in method '{Method?.Name ?? "unknown"}'. " +
                        $"This IR node type must be implemented or added as an explicit case.");
            }
        }

        #endregion

        #region Value Visitors - Implementation

        // Parameters
        /// <summary>Parameters need no code in the body; emits nothing.</summary>
        /// <param name="parameter">The IR parameter.</param>
        public virtual void GenerateCode(Parameter parameter)
        {
            // Parameters are typically handled in the kernel generator
        }

        // Arithmetic
        /// <summary>
        /// Base binary arithmetic codegen: WGSL operators and builtins, with emulated 64-bit operands routed
        /// through the emulation library. The kernel generator overrides this.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(BinaryArithmeticValue value)
        {
            var target = Load(value);
            var left = Load(value.Left);
            var right = Load(value.Right);

            string op = value.Kind switch
            {
                BinaryArithmeticKind.Add => "+",
                BinaryArithmeticKind.Sub => "-",
                BinaryArithmeticKind.Mul => "*",
                BinaryArithmeticKind.Div => "/",
                BinaryArithmeticKind.And => "&",
                BinaryArithmeticKind.Or => "|",
                BinaryArithmeticKind.Xor => "^",
                BinaryArithmeticKind.Shl => "<<",
                BinaryArithmeticKind.Shr => ">>",
                BinaryArithmeticKind.Min => "min",
                BinaryArithmeticKind.Max => "max",
                BinaryArithmeticKind.Rem when TypeGenerator[value.Left.Type].StartsWith("f") => "frem",
                BinaryArithmeticKind.Rem => "%",
                BinaryArithmeticKind.PowF => "pow_func",
                BinaryArithmeticKind.Atan2F => "atan2_func",
                BinaryArithmeticKind.BinaryLogF => "binarylog_func",
                BinaryArithmeticKind.CopySignF => "copysign_func",
                _ => "+"
            };

            Declare(target);

            if (op == "frem")
            {
                AppendLine($"{target} = {left} - {right} * trunc({left} / {right});");
                return;
            }

            // emu_f64 dispatch - the base path serves [NoInlining] helper functions, where
            // `double + double` otherwise came out as a component-wise vec2/vec4 add (the kernel
            // generator has its own copy of this table).
            if (Backend.EnableF64Emulation
                && (TypeGenerator[value.Left.Type] == "emu_f64" || TypeGenerator[value.Right.Type] == "emu_f64"))
            {
                string? emulF64Func = value.Kind switch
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
                if (emulF64Func != null)
                {
                    AppendLine($"{target} = {emulF64Func}({left}, {right});");
                    return;
                }
            }

            // emu_i64 / emu_u64 dispatch — base path is shared with helpers
            // (WGSLFunctionGenerator inherits this). Without this dispatch, a
            // helper that does `long a + long b` would emit `vec2<u32> + vec2<u32>`
            // which is component-wise (no carry propagation) and produces wrong
            // results. Mirrors WGSLKernelFunctionGenerator.GenerateCode at line 5397+
            // for: Add, Sub, Mul, And, Or, Xor — Shl/Shr handled in their own branch
            // below; Min/Max handled in their own branch above.
            // (Bug D follow-up, 2026-05-05.)
            if (Backend.EnableI64Emulation
                && (TypeGenerator[value.Left.Type] == "emu_i64" || TypeGenerator[value.Left.Type] == "emu_u64"
                    || TypeGenerator[value.Right.Type] == "emu_i64" || TypeGenerator[value.Right.Type] == "emu_u64"
                    || value.BasicValueType == BasicValueType.Int64))
            {
                bool isUnsignedI64 = TypeGenerator[value.Left.Type] == "emu_u64"
                    || TypeGenerator[value.Right.Type] == "emu_u64"
                    || value.IsUnsigned;
                string? emulI64Func = value.Kind switch
                {
                    BinaryArithmeticKind.Add => "i64_add",
                    BinaryArithmeticKind.Sub => "i64_sub",
                    BinaryArithmeticKind.Mul => isUnsignedI64 ? "u64_mul" : "i64_mul",
                    // `/` and `%` on the vec2<u32> divided the two words independently
                    BinaryArithmeticKind.Div => isUnsignedI64 ? "u64_div" : "i64_div",
                    BinaryArithmeticKind.Rem => isUnsignedI64 ? "u64_rem" : "i64_rem",
                    BinaryArithmeticKind.And => "i64_and",
                    BinaryArithmeticKind.Or => "i64_or",
                    BinaryArithmeticKind.Xor => "i64_xor",
                    _ => null
                };
                if (TryWideningMultiplyExpr(value) is string wideningMultiply)
                {
                    AppendLine($"{target} = {wideningMultiply};");
                    return;
                }
                if (emulI64Func != null)
                {
                    AppendLine($"{target} = {emulI64Func}({left}, {right});");
                    return;
                }
                // Other kinds (Shl/Shr/Min/Max) fall through to their
                // dedicated branches below, which already handle emu_i64 LHS.
            }

            // Handle pointer arithmetic (e.g., &(*ptr)[offset])
            if (value.Kind == BinaryArithmeticKind.Add)
            {
                if (value.Left.Type.IsPointerType)
                {
                    AppendLine($"{target} = &(*{left})[{right}];");
                    return;
                }
                else if (value.Right.Type.IsPointerType)
                {
                    AppendLine($"{target} = &(*{right})[{left}];");
                    return;
                }
            }

            if (value.Kind == BinaryArithmeticKind.Min || value.Kind == BinaryArithmeticKind.Max)
            {
                // Check for emulated 64-bit types first.
                // WGSL's min()/max() are component-wise on vec2, which is WRONG for 64-bit values.
                // Use the emulation functions (i64_max, u64_max, f64_max, etc.) instead.
                //
                // Two detection paths:
                // 1. TypeGenerator lookup → "emu_i64" / "emu_u64" / "emu_f64"
                // 2. BasicValueType fallback → Int64/Float64 when emulation is enabled
                //    This catches cases where IR intermediate values may not map correctly via TypeGenerator.
                var leftType = TypeGenerator[value.Left.Type];
                bool isEmu64 = leftType == "emu_i64" || leftType == "emu_u64" || leftType == "emu_f64";
                
                // Fallback: check BasicValueType when emulation options are enabled
                if (!isEmu64 && Backend.EnableI64Emulation && 
                    (value.BasicValueType == BasicValueType.Int64))
                {
                    isEmu64 = true;
                    leftType = value.IsUnsigned ? "emu_u64" : "emu_i64";
                }
                else if (!isEmu64 && Backend.EnableF64Emulation && 
                    value.BasicValueType == BasicValueType.Float64)
                {
                    isEmu64 = true;
                    leftType = "emu_f64";
                }
                
                if (isEmu64)
                {
                    string prefix = leftType switch
                    {
                        "emu_f64" => "f64",
                        "emu_u64" => "u64",
                        "emu_i64" => "i64",
                        _ => "i64"
                    };
                    string emuOp = value.Kind == BinaryArithmeticKind.Max ? "max" : "min";
                    AppendLine($"{target} = {prefix}_{emuOp}({left}, {right});");
                }
                // For unsigned integer min/max, WGSL's min()/max() are type-overloaded:
                // min(i32, i32) is signed, min(u32, u32) is unsigned.
                // When ILGPU flags the operation as unsigned, bitcast operands to u32
                // and the result back to i32.
                else if (value.IsUnsigned && value.BasicValueType == BasicValueType.Int32)
                {
                    AppendLine($"{target} = bitcast<i32>({op}(bitcast<u32>({left}), bitcast<u32>({right})));");
                }
                else
                {
                    AppendLine($"{target} = {op}({left}, {right});");
                }
            }
            else if (op == "pow_func")
            {
                // WGSL pow(x,y) is undefined for x<0; same negative-base guard as
                // WGSLKernelFunctionGenerator and GLSLCodeGenerator (rc.21 fix).
                AppendLine($"{target} = pow(abs({left}), {right}) * select(1.0, -1.0, ({left} < 0.0) && ((abs({right}) % 2.0) >= 1.0));");
            }
            else if (op == "atan2_func")
            {
                AppendLine($"{target} = atan2({left}, {right});");
            }
            else if (op == "binarylog_func")
            {
                AppendLine($"{target} = {BinaryLogExpression(value, left.ToString(), right.ToString())};");
            }
            else if (op == "copysign_func")
            {
                // WGSL has no copysign builtin. Test the SIGN BIT of right: sign(right) * abs(left)
                // zeroed the result for right == 0 and dropped the sign of -0.0.
                AppendLine($"{target} = {CopySignExpression(left.ToString(), right.ToString())};");
            }
            else if (value.Kind == BinaryArithmeticKind.Shl || value.Kind == BinaryArithmeticKind.Shr)
            {
                // WGSL shift operators require the right operand to be u32 -
                // `i32 << i32` fails to compile with "no matching overload".
                // Wrap in u32(...). Mirrors the kernel-side handler at
                // WGSLKernelFunctionGenerator line 4778-4779; needed here for
                // the helper fn-def emission path (which uses this base
                // handler unmodified). Triggered by `i * 2` (Tuvok's iDCT
                // 16x16 helper has dozens of shifts in the butterfly).
                //
                // For emu_i64/emu_u64 LHS, WGSL has no `vec2<u32> >> u32` overload —
                // WGSL only supports `T >> u32` where T is i32/u32, or `vecN<T> >> vecN<u32>`.
                // Use the i64/u64 emulation library helpers instead.
                // Surfaced 2026-05-05 by Tuvok's AV1 walker on local.7: helper
                // `cdfBase >> 1` (where cdfBase is `long`) emitted
                // `vec2<u32> >> u32(...)` which Tint rejected. (Bug D follow-up.)
                string leftShType = TypeGenerator[value.Left.Type];
                if (Backend.EnableI64Emulation && (leftShType == "emu_i64" || leftShType == "emu_u64"))
                {
                    string shHelper = value.Kind == BinaryArithmeticKind.Shl
                        ? "i64_shl"
                        : (leftShType == "emu_u64" || value.IsUnsigned ? "u64_shr" : "i64_shr");
                    AppendLine($"{target} = {ConstantEmulatedShiftOrCall(shHelper, left.ToString(), value.Right, right.ToString())};");
                }
                else if (value.Left.BasicValueType == BasicValueType.Int32
                    && (value.IsUnsigned || value.Kind == BinaryArithmeticKind.Shl))
                {
                    // uint lives in an i32 (BasicValueType has no UInt32) and WGSL `i32 >> u32`
                    // is ARITHMETIC - an unsigned >> must go through u32 to zero-fill, or a
                    // high-bit-set uint shifts in ones (0x80000000 >> 12 = 0xFFF80000). Shl goes
                    // through u32 too, avoiding signed-shift UB into the sign bit. Same as the
                    // WGSLKernelFunctionGenerator handler; this base one serves [NoInlining]
                    // helper functions, which silently used the arithmetic shift.
                    AppendLine($"{target} = bitcast<i32>(bitcast<u32>({left}) {op} u32({right}));");
                }
                else
                {
                    AppendLine($"{target} = {left} {op} u32({right});");
                }
            }
            else if ((value.Kind == BinaryArithmeticKind.Div || value.Kind == BinaryArithmeticKind.Rem)
                && value.IsUnsigned
                && value.Left.BasicValueType == BasicValueType.Int32
                && !TypeGenerator[value.Left.Type].StartsWith("vec") && !TypeGenerator[value.Right.Type].StartsWith("vec"))
            {
                // WGSL `i32 / i32` and `i32 % i32` are SIGNED; a high-bit-set uint operand gives
                // the wrong quotient/remainder. Same bitcast as the kernel handler.
                AppendLine($"{target} = bitcast<i32>(bitcast<u32>({left}) {op} bitcast<u32>({right}));");
            }
            else if (value.Kind == BinaryArithmeticKind.Div && CorrectlyRoundedF32
                && TypeGenerator[value.Left.Type] == "f32" && TypeGenerator[value.Right.Type] == "f32")
            {
                // correctly rounded, as .NET (WGSL allows 2.5 ulp; WGSLEmulationLibrary.F32CorrectlyRoundedFunctions)
                AppendLine($"{target} = _f32_div_rn({left}, {right});");
            }
            else if (value.Kind == BinaryArithmeticKind.Div && CorrectlyRoundedF32
                && TypeGenerator[value.Left.Type] == "f16" && TypeGenerator[value.Right.Type] == "f16")
            {
                // native f16 division is not correctly rounded (1,160 of 4,096 quotients 1 ulp off .NET); .NET divides in
                // float and rounds, which equals the correctly rounded f16 quotient (24 >= 2 * 11 + 2 bits)
                AppendLine($"{target} = f16(_f32_div_rn(f32({left}), f32({right})));");
            }
            else
            {
                AppendLine($"{target} = {left} {op} {right};");
            }
        }

        /// <summary>
        /// True unless the context runs <see cref="MathMode.Fast"/>: f32 `/` and sqrt are emitted as the correctly
        /// rounded _f32_div_rn / _f32_sqrt_rn (WGSLEmulationLibrary.F32CorrectlyRoundedFunctions), which give what .NET
        /// gives; WGSL's own `/` (2.5 ulp) and sqrt differed from .NET on D3D.
        /// </summary>
        protected bool CorrectlyRoundedF32 => Backend.Context.Properties.MathMode < MathMode.Fast;

        /// <summary>The f32 sin / cos / tan to emit: the accurate one (EmulationLibrary.F32TrigFunctions) unless MathMode.Fast.</summary>
        protected string TrigFunction(string name)
        {
            if (!CorrectlyRoundedF32)
                return name;
            // the sincos range reduction reads the opaque zero on a compiler that reassociates (WGSLEmulationLibrary._f32_cwq)
            if (name is "sin" or "cos" or "tan" && Backend.GuardF64ErrorTerms)
                System.Threading.Interlocked.Exchange(ref _baseArgs.OpaqueZero[0], 1);
            return "_f32_" + name;
        }

        /// <summary>sin / cos / tan of a value: accurate for an f32 (not for f16 or a vector) unless MathMode.Fast.</summary>
        protected string AccurateTrig(UnaryArithmeticValue value, string name, object operand) =>
            TypeGenerator[value.Type] == "f32" || TypeGenerator[value.Type] == "float"
                ? $"{TrigFunction(name)}({operand})"
                : $"{name}({operand})";

        /// <summary>
        /// log / log2 of a value: the accurate f32 one (EmulationLibrary.F32LogFunctions) for an f32 unless MathMode.Fast.
        /// The native log / log2 have an absolute error near 1 (log2(0.99999994): 24 million ulp on D3D).
        /// </summary>
        protected string AccurateLog(UnaryArithmeticValue value, string name, object operand) => AccurateTrig(value, name, operand);

        /// <summary>log10: the accurate f32 one unless MathMode.Fast, else log(x) / ln(10).</summary>
        protected string AccurateLog10(UnaryArithmeticValue value, object operand, string fallback) =>
            CorrectlyRoundedF32 && (TypeGenerator[value.Type] == "f32" || TypeGenerator[value.Type] == "float")
                ? $"_f32_log10({operand})"
                : fallback;

        /// <summary>Math.Log(a, b) = log(a) / log(b): accurate logs and a correctly rounded division for f32 unless MathMode.Fast.</summary>
        protected string BinaryLogExpression(Value value, string left, string right) =>
            CorrectlyRoundedF32 && (TypeGenerator[value.Type] == "f32" || TypeGenerator[value.Type] == "float")
                ? $"_f32_div_rn(_f32_log({left}), _f32_log({right}))"
                : $"log({left}) / log({right})";

        /// <summary>Emits a unary arithmetic operation (delegates to <c>GenerateUnOp</c>).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(UnaryArithmeticValue value)
        {
            GenerateUnOp(value);
        }

        /// <summary>
        /// Transcendental on an emulated f64, computed in f32 (f32 accuracy - the emulation
        /// libraries have no double-precision transcendentals). Applying the builtin to the
        /// emulated vector itself works per COMPONENT: cos(0.5) came out 1.8776 (cos(hi) + cos(lo)).
        /// </summary>
        private string? EmulatedF64ViaF32(UnaryArithmeticKind kind, string operand) => kind switch
        {
            UnaryArithmeticKind.SinF => $"f64_from_f32({TrigFunction("sin")}(f64_to_f32({operand})))",
            UnaryArithmeticKind.CosF => $"f64_from_f32({TrigFunction("cos")}(f64_to_f32({operand})))",
            UnaryArithmeticKind.TanF => $"f64_from_f32({TrigFunction("tan")}(f64_to_f32({operand})))",
            UnaryArithmeticKind.AsinF => $"f64_from_f32(asin(f64_to_f32({operand})))",
            UnaryArithmeticKind.AcosF => $"f64_from_f32(acos(f64_to_f32({operand})))",
            UnaryArithmeticKind.AtanF => $"f64_from_f32(atan(f64_to_f32({operand})))",
            UnaryArithmeticKind.SinhF => $"f64_from_f32(sinh(f64_to_f32({operand})))",
            UnaryArithmeticKind.CoshF => $"f64_from_f32(cosh(f64_to_f32({operand})))",
            UnaryArithmeticKind.TanhF => $"f64_from_f32(tanh(f64_to_f32({operand})))",
            UnaryArithmeticKind.ExpF => $"f64_from_f32(exp(f64_to_f32({operand})))",
            UnaryArithmeticKind.Exp2F => $"f64_from_f32(exp2(f64_to_f32({operand})))",
            UnaryArithmeticKind.LogF => $"f64_from_f32({TrigFunction("log")}(f64_to_f32({operand})))",
            UnaryArithmeticKind.Log2F => $"f64_from_f32({TrigFunction("log2")}(f64_to_f32({operand})))",
            UnaryArithmeticKind.Log10F => CorrectlyRoundedF32
                ? $"f64_from_f32(_f32_log10(f64_to_f32({operand})))"
                : $"f64_from_f32(log(f64_to_f32({operand})) / 2.302585093)",
            _ => null
        };

        private void GenerateUnOp(UnaryArithmeticValue value)
        {
            var target = Load(value);
            var operand = Load(value.Value);
            Declare(target);

            // Handle emulated emu_i64/emu_u64 negation
            var operandType = TypeGenerator[value.Value.Type];
            if (Backend.EnableI64Emulation && (operandType == "emu_i64" || operandType == "emu_u64") && value.Kind == UnaryArithmeticKind.Neg)
            {
                AppendLine($"{target} = i64_neg({operand});");
                return;
            }

            // Emulated f64: the builtins below work per COMPONENT of the (hi, lo[, ...]) vector,
            // which is only right for Neg. Abs of hi = 12345679, lo = -0.25 gave 12345679.25.
            if (Backend.EnableF64Emulation && operandType == "emu_f64")
            {
                string? f64Expr = value.Kind switch
                {
                    UnaryArithmeticKind.Neg => $"f64_neg({operand})",
                    UnaryArithmeticKind.Abs => $"f64_abs({operand})",
                    UnaryArithmeticKind.FloorF => $"f64_floor({operand})",
                    UnaryArithmeticKind.CeilingF => $"f64_ceil({operand})",
                    UnaryArithmeticKind.SqrtF => $"f64_sqrt({operand})",
                    UnaryArithmeticKind.RsqrtF => $"f64_div(f64_from_f32(1.0), f64_sqrt({operand}))",
                    UnaryArithmeticKind.RcpF => $"f64_div(f64_from_f32(1.0), {operand})",
                    _ => EmulatedF64ViaF32(value.Kind, operand.ToString())
                };
                if (f64Expr != null)
                {
                    AppendLine($"{target} = {f64Expr};");
                    return;
                }
            }
            // Emulated 64-bit integer Abs: abs() of the unsigned words was an identity (WGSL) or
            // no overload at all (GLSL).
            if (Backend.EnableI64Emulation && (operandType == "emu_i64" || operandType == "emu_u64") && value.Kind == UnaryArithmeticKind.Abs)
            {
                AppendLine($"{target} = i64_abs({operand});");
                return;
            }

            string result = value.Kind switch
            {
                UnaryArithmeticKind.Neg => $"-{operand}",
                UnaryArithmeticKind.Not => TypeGenerator[value.Value.Type] == "bool" ? $"!{operand}" : $"~{operand}",

                // Math Intrinsics (Float)
                UnaryArithmeticKind.Abs => $"abs({operand})",
                UnaryArithmeticKind.SinF => AccurateTrig(value, "sin", operand),
                UnaryArithmeticKind.CosF => AccurateTrig(value, "cos", operand),
                UnaryArithmeticKind.TanF => AccurateTrig(value, "tan", operand),
                UnaryArithmeticKind.AsinF => $"asin({operand})",
                UnaryArithmeticKind.AcosF => $"acos({operand})",
                UnaryArithmeticKind.AtanF => $"atan({operand})",
                UnaryArithmeticKind.SinhF => $"sinh({operand})",
                UnaryArithmeticKind.CoshF => $"cosh({operand})",
                UnaryArithmeticKind.TanhF => $"tanh({operand})",
                UnaryArithmeticKind.ExpF => $"exp({operand})",
                UnaryArithmeticKind.Exp2F => $"exp2({operand})",
                UnaryArithmeticKind.LogF => AccurateLog(value, "log", operand),
                UnaryArithmeticKind.Log2F => AccurateLog(value, "log2", operand),
                UnaryArithmeticKind.SqrtF => operandType == "f32" && CorrectlyRoundedF32 ? $"_f32_sqrt_rn({operand})" : $"sqrt({operand})",
                UnaryArithmeticKind.RsqrtF => $"1.0 / sqrt({operand})", // Manual inverseSqrt
                // the IR turns `1f / x` into RcpF: the same correctly rounded division as `a / b` (WGSL's own was 1 ulp off for 14 %
                // of random x on an RTX 4070, 2026-12-16)
                UnaryArithmeticKind.RcpF => operandType == "f32" && CorrectlyRoundedF32 ? $"_f32_div_rn(1.0, {operand})" : $"1.0 / {operand}",
                UnaryArithmeticKind.FloorF => $"floor({operand})",
                UnaryArithmeticKind.CeilingF => $"ceil({operand})",
                UnaryArithmeticKind.Log10F => AccurateLog10(value, operand, $"(log({operand}) / 2.302585093)"),
                // Bit-level NaN/Inf detection for f32 — GPU shader compilers may
                // optimize away `val != val` or flush NaN in comparisons.
                // f32 NaN: exponent=0xFF, mantissa!=0. f32 Inf: exponent=0xFF, mantissa==0.
                // emu_f64 routes to f64_is_nan / f64_is_inf helpers (vec2/vec4
                // comparisons would return vec2<bool>/vec4<bool>, not bool).
                UnaryArithmeticKind.IsNaNF => operandType == "f32"
                    ? $"((bitcast<u32>({operand}) & 0x7F800000u) == 0x7F800000u && (bitcast<u32>({operand}) & 0x007FFFFFu) != 0u)"
                    : operandType == "f16"
                        // Native f16: pack into vec2<f16> for valid bitcast<u32>; bottom 16 bits = f16 bits.
                        // f16 NaN: exponent (bits 14-10) all 1s = 0x7C00, mantissa (bits 9-0) nonzero.
                        ? $"((bitcast<u32>(vec2<f16>({operand}, 0.0h)) & 0x7C00u) == 0x7C00u && (bitcast<u32>(vec2<f16>({operand}, 0.0h)) & 0x03FFu) != 0u)"
                        : operandType == "emu_f64"
                            ? $"f64_is_nan({operand})"
                            : $"({operand} != {operand})",
                UnaryArithmeticKind.IsInfF => operandType == "f32"
                    ? $"((bitcast<u32>({operand}) & 0x7FFFFFFFu) == 0x7F800000u)"
                    : operandType == "f16"
                        // f16 Inf: exponent all 1s AND mantissa zero = bits 14-0 == 0x7C00 (sign-stripped).
                        ? $"((bitcast<u32>(vec2<f16>({operand}, 0.0h)) & 0x7FFFu) == 0x7C00u)"
                        : operandType == "emu_f64"
                            ? $"f64_is_inf({operand})"
                            : $"(abs({operand}) == (1.0 / 0.0))",
                UnaryArithmeticKind.IsFinF => operandType == "f32"
                    ? $"((bitcast<u32>({operand}) & 0x7F800000u) != 0x7F800000u)"
                    : operandType == "f16"
                        // f16 Finite: exponent != all 1s.
                        ? $"((bitcast<u32>(vec2<f16>({operand}, 0.0h)) & 0x7C00u) != 0x7C00u)"
                        : operandType == "emu_f64"
                            ? $"(!f64_is_nan({operand}) && !f64_is_inf({operand}))"
                            : $"(({operand} == {operand}) && (abs({operand}) != (1.0 / 0.0)))",

                // Bit Operations
                UnaryArithmeticKind.PopC => $"i32(countOneBits({operand}))",
                UnaryArithmeticKind.CLZ => $"i32(countLeadingZeros({operand}))",
                UnaryArithmeticKind.CTZ => $"i32(countTrailingZeros({operand}))",

                _ => "DEBUG_MISSING"
            };

            if (result == "DEBUG_MISSING")
            {
                AppendLine($"// [WGSL] Unhandled UnaryArithmeticKind: {value.Kind}");
                result = $"unhandled_unary({operand})";
            }

            AppendLine($"{target} = {result};");
        }

        /// <summary>Emits a ternary arithmetic value; multiply-add becomes WGSL <c>fma(a, b, c)</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(TernaryArithmeticValue value)
        {
            var target = Load(value);
            var first = Load(value.First);
            var second = Load(value.Second);
            var third = Load(value.Third);
            Declare(target);

            // Emulated f64 (Dekker vec2 / Ozaki vec4) has no fma(): Math.FusedMultiplyAdd reaches this
            // op through RemappedIntrinsics since 5.4.18 (it used to hit the emulated-f64 intrinsic
            // handler), so it must emit the same f64 helper that handler does.
            if ((value.Kind == TernaryArithmeticKind.MultiplyAdd || value.Kind == TernaryArithmeticKind.MultiplyAddEstimate)
                && Backend.EnableF64Emulation
                && TypeGenerator[value.First.Resolve().Type] == "emu_f64")
            {
                // MultiplyAdd rounds once (exact in the Ieee mode); MultiplyAddEstimate may round twice.
                AppendLine(value.Kind == TernaryArithmeticKind.MultiplyAdd
                    ? $"{target} = f64_fma({first}, {second}, {third});"
                    : $"{target} = f64_add(f64_mul({first}, {second}), {third});");
                return;
            }

            string result = value.Kind switch
            {
                TernaryArithmeticKind.MultiplyAdd => $"fma({first}, {second}, {third})",
                // float/double.MultiplyAddEstimate: the hardware fma, one instruction.
                TernaryArithmeticKind.MultiplyAddEstimate => $"fma({first}, {second}, {third})",
                _ => $"({first} * {second} + {third})"
            };

            AppendLine($"{target} = {result};");
        }

        // Comparisons
        /// <summary>
        /// Base comparison codegen: WGSL comparison operators, with emulated 64-bit operands routed through the
        /// emulation library's compare helpers. The kernel generator overrides this.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(CompareValue value)
        {
            var target = Load(value);
            var left = Load(value.Left);
            var right = Load(value.Right);
            Declare(target);

            string op = value.Kind switch
            {
                CompareKind.Equal => "==",
                CompareKind.NotEqual => "!=",
                CompareKind.LessThan => "<",
                CompareKind.LessEqual => "<=",
                CompareKind.GreaterThan => ">",
                CompareKind.GreaterEqual => ">=",
                _ => "=="
            };

            // Check for emulated 64-bit operands
            string leftType = TypeGenerator[value.Left.Type];
            string rightType = TypeGenerator[value.Right.Type];
            bool isEmulatedI64 = (leftType == "emu_i64" || leftType == "emu_u64" ||
                                  rightType == "emu_i64" || rightType == "emu_u64");

            if (isEmulatedI64)
            {
                // Use 64-bit emulation comparison functions instead of raw operators
                // (raw >= on vec2<u32> returns vec2<bool>, not bool)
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
                    AppendLine($"{target} = {emulFunc}({left}, {right});");
                    return;
                }
            }

            bool isEmulatedF64 = (leftType == "emu_f64" || rightType == "emu_f64");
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
                    if (value.IsUnsignedOrUnordered && value.Kind != CompareKind.NotEqual)
                    {
                        AppendLine(
                            $"{target} = (f64_is_nan({left}) || f64_is_nan({right})) || {emulFunc}({left}, {right});");
                    }
                    else
                    {
                        AppendLine($"{target} = {emulFunc}({left}, {right});");
                    }
                    return;
                }
            }

            // For unsigned integer comparisons, WGSL operators are type-sensitive:
            // i32 < i32 is signed, u32 < u32 is unsigned.
            // When ILGPU flags the comparison as unsigned, bitcast operands to u32.
            bool needsUnsignedCast = value.IsUnsignedOrUnordered
                && value.Left.BasicValueType == BasicValueType.Int32
                && value.Kind != CompareKind.Equal
                && value.Kind != CompareKind.NotEqual;

            // f32 NaN safety - mirror of the kernel-function-generator override.
            // Helper functions still use this base class generator, so any
            // helper using f32 compare also needs the same NaN-safe codegen.
            bool isFloatScalar = (value.Left.BasicValueType == BasicValueType.Float32
                    || value.Left.BasicValueType == BasicValueType.Float16)
                && !leftType.StartsWith("vec") && !rightType.StartsWith("vec");
            bool isNativeFloatUnordered = isFloatScalar && value.IsUnsignedOrUnordered
                && value.Kind != CompareKind.NotEqual
                && value.Kind != CompareKind.Equal;
            bool isNativeFloatEqualLike = isFloatScalar
                && (value.Kind == CompareKind.Equal || value.Kind == CompareKind.NotEqual);

            if (needsUnsignedCast)
            {
                AppendLine($"{target} = bitcast<u32>({left}) {op} bitcast<u32>({right});");
            }
            else if (isNativeFloatUnordered)
            {
                string LIsNaN = WgslIsNaNExpr($"{left}", leftType);
                string RIsNaN = WgslIsNaNExpr($"{right}", rightType);
                AppendLine($"{target} = ({LIsNaN} || {RIsNaN} || ({left} {op} {right}));");
            }
            else if (isNativeFloatEqualLike)
            {
                string LIsNaN = WgslIsNaNExpr($"{left}", leftType);
                string RIsNaN = WgslIsNaNExpr($"{right}", rightType);
                if (value.Kind == CompareKind.Equal)
                    AppendLine($"{target} = (!({LIsNaN}) && !({RIsNaN}) && ({left} == {right}));");
                else
                    AppendLine($"{target} = ({LIsNaN} || {RIsNaN} || ({left} != {right}));");
            }
            else
            {
                AppendLine($"{target} = {left} {op} {right};");
            }
        }

        /// <summary>
        /// Emits an IEEE 754 NaN bit-pattern test for a WGSL float scalar. For f32,
        /// `bitcast&lt;u32&gt;(x)` works directly. For native f16, the operand must be
        /// packed via `vec2&lt;f16&gt;(x, 0.0h)` first because `bitcast&lt;u32&gt;(f16)`
        /// is not valid WGSL (Tint rejects with "no matching call to bitcast&lt;u32&gt;(f16)";
        /// see candidates list - only `vec2&lt;f16&gt; -&gt; u32` is valid).
        /// f16 NaN: exponent bits 14-10 all 1s = 0x7C00, mantissa bits 9-0 nonzero (0x03FF mask).
        /// f32 NaN: exponent bits 30-23 all 1s = 0x7F800000, mantissa bits 22-0 nonzero (0x007FFFFF mask).
        /// </summary>
        private static string WgslIsNaNExpr(string operand, string wgslType)
        {
            if (wgslType == "f16")
            {
                return $"((bitcast<u32>(vec2<f16>({operand}, 0.0h)) & 0x7C00u) == 0x7C00u && "
                    + $"(bitcast<u32>(vec2<f16>({operand}, 0.0h)) & 0x03FFu) != 0u)";
            }
            // f32 path. Also reached for emulated-f16 (locals are f32 in that mode) -
            // bits represent the f32 promotion of the original f16 value, so the f32
            // NaN pattern is correct after promotion.
            return $"((bitcast<u32>({operand}) & 0x7F800000u) == 0x7F800000u && "
                + $"(bitcast<u32>({operand}) & 0x007FFFFFu) != 0u)";
        }

        /// <summary>Public proxy of <see cref="WgslIsNaNExpr"/> for use by partial-class /
        /// derived generators (e.g. WGSLKernelFunctionGenerator) that need the same NaN
        /// bit-pattern emit.</summary>
        internal static string WgslIsNaNExprPublic(string operand, string wgslType)
            => WgslIsNaNExpr(operand, wgslType);

        // Conversions
        /// <summary>Emits a type conversion using <see cref="BuildConvertExpression"/>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(ConvertValue value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {BuildConvertExpression(value, source)};");
        }

        /// <summary>
        /// The expression for a Math/XMath call on EMULATED f64 operands (emu_f64 is
        /// a vector of f32 components), or null if <paramref name="name"/> is not a math function.
        /// The built-ins would run per COMPONENT - round(hi) + round(lo) is not round(hi + lo)
        /// (2.5000000001 = 2.5 + 1e-10 came out 2), and floor/abs/min/max/sign likewise - so the
        /// exact operations go to the emulation library and the transcendentals through f32
        /// (f32 accuracy, the same contract as the unary emulated-f64 path).
        /// </summary>
        internal static string? EmulatedF64MathExpression(string name, IReadOnlyList<string> a)
        {
            int n = a.Count;
            if (n == 1)
            {
                string? exact = name switch
                {
                    _ when name.Contains("RoundAwayFromZero") => $"f64_round_away({a[0]})",
                    _ when name.Contains("Round") => $"f64_round_even({a[0]})",
                    _ when name.Contains("Truncate") => $"f64_trunc({a[0]})",
                    _ when name.Contains("Floor") => $"f64_floor({a[0]})",
                    _ when name.Contains("Ceiling") => $"f64_ceil({a[0]})",
                    _ when name.Contains("Rsqrt") || name.Contains("ReciprocalSqrt") => $"f64_div(f64_from_f32(1.0), f64_sqrt({a[0]}))",
                    _ when name.Contains("Rcp") => $"f64_div(f64_from_f32(1.0), {a[0]})",
                    _ when name.Contains("Sqrt") => $"f64_sqrt({a[0]})",
                    _ when name.Contains("Abs") => $"f64_abs({a[0]})",
                    _ when name.Contains("Sign") => $"select(select(0, 1, f64_gt({a[0]}, f64_from_f32(0.0))), -1, f64_lt({a[0]}, f64_from_f32(0.0)))",
                    _ => null
                };
                if (exact != null) return exact;
                string? f32Func = name switch
                {
                    _ when name.Contains("Asin") => "asin",
                    _ when name.Contains("Acos") => "acos",
                    _ when name.Contains("Atan") => "atan",
                    _ when name.Contains("Sinh") => "sinh",
                    _ when name.Contains("Cosh") => "cosh",
                    _ when name.Contains("Tanh") => "tanh",
                    _ when name.Contains("Sin") => "sin",
                    _ when name.Contains("Cos") => "cos",
                    _ when name.Contains("Tan") => "tan",
                    _ when name.Contains("Exp2") => "exp2",
                    _ when name.Contains("Exp") => "exp",
                    _ when name.Contains("Log10") => "log10",
                    _ when name.Contains("Log2") => "log2",
                    _ when name.Contains("Log") => "log",
                    _ => null
                };
                if (f32Func == null) return null;
                string x = $"f64_to_f32({a[0]})";
                string call = f32Func == "log10" ? $"(log({x}) * 0.4342944819)" : $"{f32Func}({x})";
                return $"f64_from_f32({call})";
            }
            if (n == 2)
            {
                return name switch
                {
                    _ when name.Contains("IEEERemainder") => $"f64_ieee_rem({a[0]}, {a[1]})",
                    _ when name.Contains("Atan2") => $"f64_atan2({a[0]}, {a[1]})",
                    _ when name.Contains("Pow") => $"f64_pow({a[0]}, {a[1]})",
                    _ when name.Contains("CopySign") => $"f64_copysign({a[0]}, {a[1]})",
                    _ when name.Contains("Min") => $"f64_min({a[0]}, {a[1]})",
                    _ when name.Contains("Max") => $"f64_max({a[0]}, {a[1]})",
                    _ => null
                };
            }
            if (n == 3)
            {
                return name switch
                {
                    _ when name.Contains("Clamp") => $"f64_min(f64_max({a[0]}, {a[1]}), {a[2]})",
                    _ when name.Contains("FusedMultiplyAdd") => $"f64_fma({a[0]}, {a[1]}, {a[2]})",
                    _ => null
                };
            }
            return null;
        }

        /// <summary>
        /// Registered Math intrinsic handlers (GenerateRound, GenerateMin, ...) emit the WGSL
        /// built-in; on an emulated-f64 operand that built-in runs per component. Emits the
        /// exact form instead and returns true, or returns false for a non-emulated call.
        /// </summary>
        private static bool TryEmitEmulatedF64Intrinsic(WGSLCodeGenerator cg, Value value, string name)
        {
            if (value is not MethodCall mc || !cg.Backend.EnableF64Emulation || mc.Count == 0
                || cg.TypeGenerator[mc[0].Resolve().Type] != "emu_f64")
                return false;
            var target = cg.LoadIntrinsicValue(value);
            var args = new List<string>(mc.Count);
            for (int i = 0; i < mc.Count; i++)
                args.Add(cg.LoadIntrinsicValue(mc[i].Resolve()).ToString());
            var expr = EmulatedF64MathExpression(name, args);
            if (expr == null) return false;
            cg.Declare(target);
            cg.AppendLine($"{target} = {expr};");
            return true;
        }

        /// <summary>
        /// Math.CopySign for a scalar f32/f16: |x| carrying the SIGN BIT of y. The sign is read
        /// from the bits (via f32, so an f16 y works too) - a `y >= 0.0` test sends -0.0 to +.
        /// </summary>
        protected static string CopySignExpression(string x, string y) =>
            $"select(abs({x}), -abs({x}), (bitcast<u32>(f32({y})) >> 31u) != 0u)";

        /// <summary>
        /// One statement that stores <paramref name="bits"/> (an unshifted u32) into the bit-range <paramref name="mask"/>
        /// &lt;&lt; <paramref name="shift"/> of the packed <c>atomic&lt;u32&gt;</c> word <paramref name="wordPtr"/> (a WGSL
        /// pointer expression), leaving the other bits alone: a byte, half, nibble or packed struct field that shares its
        /// word with neighbouring elements other threads write.
        /// The new value's bits are SET first (atomicOr), then the bits it does not have are cleared (atomicAnd): both touch
        /// only this element's bits, so neighbours are safe, and a store of the value the element already holds changes
        /// nothing at any moment. The old order (atomicAnd to clear, then atomicOr) showed the element as 0 between the two,
        /// so a thread reading it while its owner stored, even the same value, got 0 (SpawnDev.Codecs WebP cleanup,
        /// 2026-10-27: a pixel copied from a pixel its own thread was storing read back 0). Many threads storing one value
        /// to one element (a flag) agree. Only a read racing a store that CHANGES the element can see old | new, in a
        /// program whose read is racy anyway.
        /// A compare-exchange loop would give old-or-new even then, but MEASURED it multiplies the D3D pipeline compile of
        /// kernels with many byte stores (Codecs Vp9EntropyStepKernel 78 s -> 289 s, a 256-store predictor 3 s -> 17 s
        /// under node Dawn / FXC); this order costs the same two atomics as before.
        /// </summary>
        protected static string SubWordAtomicStore(string wordPtr, string mask, string shift, string bits) =>
            $"{{ let _swp = {wordPtr}; let _sws = {shift}; let _swb = ({bits}) & {mask}u; " +
            $"atomicOr(_swp, _swb << _sws); atomicAnd(_swp, ~((~_swb & {mask}u) << _sws)); }}";

        /// <summary>
        /// The WGSL expression for a <see cref="ConvertValue"/> - shared by kernel bodies and
        /// [NoInlining] helper functions so a conversion means the same thing in both. The
        /// helper path used to have its own, much thinner version: every 32-to-64-bit widening
        /// zero-extended (so `(long)negativeInt` came out positive), an f32 widened to emulated
        /// f64 was stored as raw float BITS, and every 64-to-32 narrowing took `.x` (garbage for
        /// an emulated f64).
        /// </summary>
        protected string BuildConvertExpression(ConvertValue value, Variable source)
        {
            // A conversion INTO bf16 / FP8 / FP4 (held in an f32) rounds to the type's grid; it was the plain f32
            // conversion and rounded only at a store to a buffer of the type, so float -> T -> float was the identity
            // (SpawnDev.ILGPU.ML's bf16 hi + lo split of fp16 biases got lo = 0; Tuvok 2026-11-14).
            // From an (emulated) double: demote with round-to-odd so the rounding to the narrow type is the only one, as
            // from a double on the host (through f64_to_f32 a double just above a midpoint of the type rounded twice)
            if (value.Value.BasicValueType == BasicValueType.Float64 && TypeGenerator[value.Value.Type] == "emu_f64"
                && value.BasicValueType is BasicValueType.Float16 or BasicValueType.BFloat16 or BasicValueType.Float8E4M3
                    or BasicValueType.Float8E5M2 or BasicValueType.Float4E2M1)
            {
                string rto = $"f64_to_f32_rto({source})";
                if (value.BasicValueType == BasicValueType.Float16 && Backend.HasShaderF16)
                    return $"f16({rto})";
                if (value.BasicValueType == BasicValueType.Float16)
                    _kernelReferencesF16Helpers = true;
                return string.Format(System.Globalization.CultureInfo.InvariantCulture, LowPrecisionRoundTrip(value.BasicValueType)!, rto);
            }
            string core = BuildConvertExpressionCore(value, source);
            if (value.Value.BasicValueType != value.BasicValueType)
            {
                switch (value.BasicValueType)
                {
                    // Half without shader-f16 is held in an f32 too: (Half)x was f32(x), the identity (+ - * / of Half
                    // operands converted from float were 1 ulp off .NET on 1,139 to 1,362 of 4,096)
                    case BasicValueType.Float16 when !Backend.HasShaderF16:
                        _kernelReferencesF16Helpers = true;
                        return $"_f16_to_f32(_f32_to_f16(f32({core})))";
                    case BasicValueType.BFloat16: return $"_bf16_to_f32(_f32_to_bf16(f32({core})))";
                    case BasicValueType.Float8E4M3: return $"_e4m3_to_f32(_f32_to_e4m3(f32({core})))";
                    case BasicValueType.Float8E5M2: return $"_e5m2_to_f32(_f32_to_e5m2(f32({core})))";
                    case BasicValueType.Float4E2M1: return $"_e2m1_to_f32(_f32_to_e2m1(f32({core})))";
                }
            }
            return core;
        }

        private string BuildConvertExpressionCore(ConvertValue value, Variable sourceVariable)
        {
            var targetType = TypeGenerator[value.Type];

            // Fix: Handle Vector to Scalar conversion (e.g. i32(vec2)) which WGSL forbids
            var sourceType = TypeGenerator[value.Value.Type];

            bool isVectorSource = sourceType.StartsWith("vec");
            bool isScalarTarget = !targetType.StartsWith("vec") && !targetType.StartsWith("mat") && !targetType.StartsWith("array")
                                  && targetType != "emu_f64" && targetType != "emu_i64" && targetType != "emu_u64";

            // Detect unsigned source conversion (e.g. uint → float)
            bool isSourceUnsigned = (value.Flags & ConvertFlags.SourceUnsigned) == ConvertFlags.SourceUnsigned;
            bool isTargetUnsigned = (value.Flags & ConvertFlags.TargetUnsigned) == ConvertFlags.TargetUnsigned;

            // A SUB-WORD source (Int8 / Int16, held in an i32) is re-extended by THIS convert's sign before any
            // widening, to every target (i32, f32/f16, emu_i64, emu_f64), as the Wasm backend does. The IR's integer
            // types carry no sign (byte and sbyte are both Int8, ushort and short both Int16), so the i32 may hold the
            // value extended either way, and the convert's SourceUnsigned is the one authoritative sign:
            // - a sign reinterpret the IR elides: PrecisionConvert.ConvertToSingle((sbyte)byteView[i]) was f32 of the
            //   zero-extended byte (255, not -1), (long)(sbyte)b likewise; `(short)Interop.FloatAsInt(half) >> 15`
            //   (AscendingHalf's ones-complement mask) needs the sign-extended i32;
            // - a load whose sign the generator could not find: through 5.4.61 a byte / ushort view inside a body struct
            //   (an ArrayView1D<byte, Dense> parameter is one) loaded SIGN-extended, so ConvertToSingle<byte>(255) was
            //   f32(bitcast<u32>(-1)) = 4294967295 (Tuvok's UINT8 repro; the load is fixed too, see
            //   IsUnsignedBodyStructSubWordView). Idempotent for an already-extended value.
            string source = sourceVariable.ToString();
            var subWordSource = value.Value.BasicValueType;
            if ((subWordSource == BasicValueType.Int8 || subWordSource == BasicValueType.Int16)
                && sourceType == "i32" && value.BasicValueType != subWordSource)
            {
                uint bits = subWordSource == BasicValueType.Int8 ? 8u : 16u;
                source = isSourceUnsigned
                    ? $"({source} & {(bits == 8u ? "0xFFi" : "0xFFFFi")})"
                    : $"extractBits({source}, 0u, {bits}u)";
            }

            // Emulated type detection
            bool isEmulatedF64Target = Backend.EnableF64Emulation && targetType == "emu_f64";
            bool isEmulatedI64Target = Backend.EnableI64Emulation && (targetType == "emu_i64" || targetType == "emu_u64");
            bool isEmulatedF64Source = Backend.EnableF64Emulation && sourceType == "emu_f64";
            bool isEmulatedI64Source = Backend.EnableI64Emulation && (sourceType == "emu_i64" || sourceType == "emu_u64");

            // ---- TARGET is emulated emu_f64 ----
            if (isEmulatedF64Target)
            {
                if (isEmulatedF64Source)
                {
                    // emu_f64 → emu_f64: just assign
                    return $"{source}";
                }
                else if (isEmulatedI64Source)
                {
                    // Exact, rounded to nearest in the integer domain (F64ExactConversionFunctions).
                    // Was f64_from_f32(f32(i64_to_i32(x))): the high word was simply dropped.
                    return isSourceUnsigned ? $"f64_from_u64({source})" : $"f64_from_i64({source})";
                }
                else if (isVectorSource)
                {
                    // vec → emu_f64: extract .x component
                    return $"f64_from_f32(f32({source}.x))";
                }
                else if (sourceType == "f32")
                {
                    return $"f64_from_f32({source})";
                }
                else if (sourceType == "u32" || (isSourceUnsigned && sourceType == "i32"))
                {
                    // Exact (every 32-bit integer is a double). Was f64_from_f32(f32(x)), which
                    // rounded anything past 24 bits: (double)int.MaxValue came out 2147483648.
                    return sourceType == "u32" ? $"f64_from_u32({source})" : $"f64_from_u32(bitcast<u32>({source}))";
                }
                else if (sourceType == "i32")
                {
                    return $"f64_from_i32({source})";
                }
                else
                {
                    // bool / f16 / other scalar → emu_f64 through f32 (exact for these)
                    return $"f64_from_f32(f32({source}))";
                }
            }

            // ---- TARGET is emulated emu_i64/emu_u64 ----
            if (isEmulatedI64Target)
            {
                if (isEmulatedI64Source)
                {
                    // emu_i64 → emu_i64 (or emu_u64 → emu_u64): just assign
                    return $"{source}";
                }
                else if (isEmulatedF64Source)
                {
                    // Truncating, saturating like .NET 9+ (NaN -> 0). Was i64_from_i32(i32(f32(x))):
                    // rounded to 24 bits, then clipped to 32.
                    return isTargetUnsigned ? $"f64_to_u64({source})" : $"f64_to_i64({source})";
                }
                else if (isVectorSource)
                {
                    // Generic vec → emu_i64: extract .x, cast to i32, then widen
                    if (targetType == "emu_u64")
                        return $"u64_from_u32(u32({source}.x))";
                    else
                        return $"i64_from_i32(i32({source}.x))";
                }
                else if (sourceType == "i32")
                {
                    // A C# `uint` widening to a 64-bit type also lands here with sourceType=="i32"
                    // (this backend doesn't carry a separate WGSL-level u32 IR type all the way
                    // through arithmetic - unsignedness survives only as the ConvertFlags.SourceUnsigned
                    // bit, computed above as isSourceUnsigned but never previously checked in this branch).
                    // Zero-extend when it's actually unsigned - matches C# semantics: `(long)(uint)x`
                    // zero-extends exactly like `(ulong)(uint)x` does, since a uint's value is never
                    // negative, regardless of the destination's own signedness. Confirmed via
                    // SpawnDev.ILGPU.DemoConsole's autolykos2-wgsl-dump probe:
                    // `((ulong)height << 32) | Bswap32(index)` (both `uint`) compiled to two
                    // back-to-back unconditional `i64_from_i32(...)` calls, corrupting any value
                    // with bit 31 set (e.g. Bswap32 of any index >= 128).
                    if (isSourceUnsigned)
                        return $"u64_from_u32(bitcast<u32>({source}))";
                    else
                        return $"i64_from_i32({source})";
                }
                else if (sourceType == "u32")
                {
                    // A genuine WGSL u32 source is always unsigned by construction, so widening it
                    // is always zero-extension - regardless of the target's nominal signedness.
                    // The previous `targetType == "emu_u64"` check here was always false: emu_i64 and
                    // emu_u64 are both `alias ... = vec2<u32>` (see the emulation library header), and
                    // this backend's TypeGenerator only ever emits the string "emu_i64" for a 64-bit
                    // integer target, never "emu_u64" - dead code, fixed for correctness even though
                    // the i32 branch above is the one actually exercised by uint arithmetic in practice.
                    return $"u64_from_u32({source})";
                }
                else if (sourceType == "f32" || sourceType == "f16")
                {
                    // Truncating, saturating (.NET 9+). Was i64_from_i32(i32(x)): clipped to 32 bits.
                    string f = sourceType == "f32" ? source.ToString() : $"f32({source})";
                    return isTargetUnsigned ? $"f32_to_u64({f})" : $"f32_to_i64({f})";
                }
                else
                {
                    // Other scalar (bool) → emu_i64
                    return $"i64_from_i32(i32({source}))";
                }
            }

            // ---- SOURCE is emulated emu_f64, target is scalar ----
            if (isEmulatedF64Source && isScalarTarget)
            {
                if (targetType == "f32")
                {
                    return $"f64_to_f32({source})";
                }
                else if (targetType == "i32")
                {
                    // Truncating, saturating (.NET 9+). Was i32(f64_to_f32(x)): the value was rounded
                    // to 24 bits BEFORE truncation, so (int)12345678.75 came out 12345679.
                    string r = isTargetUnsigned ? $"bitcast<i32>(f64_to_u32({source}))" : $"f64_to_i32({source})";
                    var dst = value.Type.BasicValueType;
                    if (dst == BasicValueType.Int16)
                        return isTargetUnsigned ? $"({r} & 0xFFFFi)" : $"extractBits({r}, 0u, 16u)";
                    if (dst == BasicValueType.Int8)
                        return isTargetUnsigned ? $"({r} & 0xFFi)" : $"extractBits({r}, 0u, 8u)";
                    return r;
                }
                else if (targetType == "u32")
                {
                    return $"f64_to_u32({source})";
                }
                else
                {
                    // bool / f16 targets: through f32
                    return $"{targetType}(f64_to_f32({source}))";
                }
            }

            // ---- SOURCE is emulated emu_i64/emu_u64, target is scalar ----
            if (isEmulatedI64Source && isScalarTarget)
            {
                if (targetType == "i32")
                {
                    // An Int8 / Int16 target narrows further: an 8/16-bit value lives in an i32
                    // extended by its sign, and a later convert of it reads that i32 (u8 -> f32 is
                    // f32(bitcast<u32>(x))). (byte)longValue kept the whole low word: a long
                    // 0x5A5A3CC8 became 1.5e9 instead of 200 through PrecisionConvert (5.4.60).
                    var dst = value.Type.BasicValueType;
                    if (dst == BasicValueType.Int16)
                        return isTargetUnsigned ? $"(i64_to_i32({source}) & 0xFFFFi)" : $"extractBits(i64_to_i32({source}), 0u, 16u)";
                    if (dst == BasicValueType.Int8)
                        return isTargetUnsigned ? $"(i64_to_i32({source}) & 0xFFi)" : $"extractBits(i64_to_i32({source}), 0u, 8u)";
                    return $"i64_to_i32({source})";
                }
                else if (targetType == "u32")
                {
                    return $"u64_to_u32({source})";
                }
                else if (targetType == "f32" || targetType == "f16")
                {
                    // Rounded to nearest over all 64 bits. Was f32(i64_to_i32(x)): the high word
                    // was dropped, so (float)(2^40 + 1) came out 1.
                    string f = isSourceUnsigned ? $"u64_to_f32({source})" : $"i64_to_f32({source})";
                    return targetType == "f32" ? f : $"f16({f})";
                }
                else
                {
                    // emu_i64 → other scalar: extract low word and cast
                    return $"{targetType}(i64_to_i32({source}))";
                }
            }

            // ---- Generic vector → scalar (non-emulated) ----
            if (isVectorSource && isScalarTarget)
            {
                return $"{targetType}({source}.x)";
            }

            // ---- Unsigned int → float: must bitcast to u32 first to preserve unsigned value ----
            if (isSourceUnsigned && sourceType == "i32" && targetType == "f32")
            {
                return $"f32(bitcast<u32>({source}))";
            }

            // ---- Standard scalar → scalar ----
            // Sub-word narrowing for Int16 / Int8 targets baked into the
            // cast expression: WGSL has no native i16/i8, so `i32(int_val)`
            // is identity. Without explicit narrowing, `(short)((x + (1<<13)) >> 14)`
            // butterfly patterns leave high bits intact (Tuvok's iDCT 16x16
            // residual). Combine into one expression because `let v_X = ...`
            // is immutable. Mirrors the base WGSL handler.
            string castExpr = $"{targetType}({source})";
            // Float -> uint: a uint lives in an i32, and i32(f) saturates at 2^31 - 1, so (uint)3e9f and
            // PrecisionConvert.ConvertFromSingle<uint>(3e9f) came out 2147483520 (5.4.60). Truncate to u32
            // (WGSL clamps to the u32 range, as .NET 9+ saturates) and keep the bits.
            if (targetType == "i32" && isTargetUnsigned && value.Type.BasicValueType == BasicValueType.Int32
                && (sourceType == "f32" || sourceType == "f16"))
                return $"bitcast<i32>(u32({source}))";
            if (targetType == "i32")
            {
                var dstBasicType = value.Type.BasicValueType;
                // WGSL `extractBits` built-in: signed extract sign-extends.
                // Single intrinsic call vs shift chain - smaller WGSL, faster
                // validator. See base WGSLCodeGenerator handler for details.
                if (dstBasicType == BasicValueType.Int16)
                    castExpr = isTargetUnsigned ? $"({castExpr} & 0xFFFFi)" : $"extractBits({castExpr}, 0u, 16u)";
                else if (dstBasicType == BasicValueType.Int8)
                    castExpr = isTargetUnsigned ? $"({castExpr} & 0xFFi)" : $"extractBits({castExpr}, 0u, 8u)";
                // A widening from a sub-word source was re-extended at the top (source).
            }
            return castExpr;
        }

        // Memory Operations
        /// <summary>
        /// Base load codegen: <c>atomicLoad</c> for atomic pointers, a direct read for local alloca vars, a
        /// <c>bitcast</c> when the pointee type differs from the result type, otherwise <c>*ptr</c>.
        /// </summary>
        /// <param name="loadVal">The IR load.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.Load loadVal)
        {
            if (TrySpanLoad(loadVal))
                return;
            var target = Load(loadVal);
            var source = Load(loadVal.Source);
            Declare(target);

            var targetType = TypeGenerator[loadVal.Type];
            string sourceType = targetType;
            bool isAtomic = IsAtomicPointer(loadVal.Source);

            if (loadVal.Source.Type is global::ILGPU.IR.Types.PointerType ptrType)
            {
                var elemType = ptrType.ElementType;
                sourceType = TypeGenerator[elemType];
            }

            // Local alloca variables are WGSL 'var' value types, not pointers — no dereference needed.
            bool isAllocaVar = _localAllocaVarNames.Contains(source.Name);

            if (isAtomic)
            {
                AppendLine($"{target} = atomicLoad({source});");
            }
            else if (isAllocaVar)
            {
                AppendLine($"{target} = {source};");
            }
            else if (targetType != sourceType)
            {
                AppendLine($"{target} = bitcast<{targetType}>(*{source});");
            }
            else
            {
                AppendLine($"{target} = *{source};");
            }
        }

        /// <summary>
        /// Base store codegen: <c>atomicStore</c> for atomic pointers, a direct assignment for local alloca vars,
        /// otherwise <c>*ptr = value</c>.
        /// </summary>
        /// <param name="storeVal">The IR store.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.Store storeVal)
        {
            if (TrySpanStore(storeVal))
                return;
            var address = Load(storeVal.Target);
            var val = Load(storeVal.Value);

            bool isAtomic = IsAtomicPointer(storeVal.Target);

            // Detect emu_f64 store: buffer stores IEEE-754 bytes, must convert from Dekker.
            string targetElemType = "";
            if (storeVal.Target.Type is global::ILGPU.IR.Types.PointerType storePtrType)
                targetElemType = TypeGenerator[storePtrType.ElementType];

            // Local alloca variables are WGSL 'var' value types, not pointers — no dereference needed.
            bool isAllocaVar = _localAllocaVarNames.Contains(address.Name);

            if (isAtomic)
            {
                AppendLine($"atomicStore({address}, {val});");
            }
            else if (isAllocaVar)
            {
                AppendLine($"{address} = {val};");
            }
            else
            {
                AppendLine($"*{address} = {val};");
            }
        }

        /// <summary>
        /// True when <paramref name="ptr"/> points to an element whose WGSL type is atomic, or to an Index1D /
        /// LongIndex1D element; loads and stores through it use <c>atomicLoad</c> / <c>atomicStore</c>.
        /// </summary>
        /// <param name="ptr">The pointer value.</param>
        /// <returns>True for an atomic pointer.</returns>
        protected virtual bool IsAtomicPointer(Value ptr)
        {
            if (ptr.Type is global::ILGPU.IR.Types.PointerType ptrType)
            {
                var elemTypeStr = TypeGenerator[ptrType.ElementType];
                if (elemTypeStr.Contains("atomic")) return true;
                var elemType = ptrType.ElementType;
                if (elemType.ToString().Contains("Index1D") || elemType.ToString().Contains("LongIndex1D"))
                    return true;
            }
            return false;
        }

        /// <summary>Base implementation emits <c>let v = &amp;source[offset];</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LoadElementAddress value)
        {
            var target = Load(value);
            var source = Load(value.Source);
            var offset = Load(value.Offset);
            AppendIndent();
            Builder.Append("let ");
            Builder.Append(target.Name);
            Builder.Append(" = ");
            Builder.Append($"&{source}[{FunctionArrayIndex(value, value.Source, offset.ToString())}];");
            Builder.AppendLine();
        }

        /// <summary>
        /// The index expression of the element address <paramref name="lea"/> into <paramref name="source"/>: when the
        /// source is a function-scope array (a local alloca, directly or through a view), the address is stored to, and
        /// its index is a choice between constants (<see cref="IsConstantChoice"/>), the index plus <c>_ilgpu_oz</c>, a
        /// zero the shader reads from <c>_scalar_params</c> (<see cref="ScalarPackingEntry.IsZeroSlot"/>).
        /// <para>
        /// Works around an NVIDIA D3D12 driver miscompile (RTX 4070, driver 32.0.15.9621; Chrome 156 / Canary 157 /
        /// Edge 148, Dawn D3D12 + DXC; SwiftShader and FXC-compiled DXBC are correct): inside a loop with a runtime trip
        /// count, a store into a function-scope array at an index the compiler can reduce to a select with a zero arm
        /// (<c>select(8, 0, i == 0)</c>, also as <c>8 * i32(i != 0)</c> or an if/else) wrote the other arm's element.
        /// Tint's HLSL and DXC's DXIL were both correct; the driver's compile of the DXIL was not. Adding a zero that
        /// no compiler can fold (a buffer load) keeps the index from being reduced to that select. Found through
        /// SpawnDev.Codecs (Geordi 2026-10-27): the BC7 encoder's candidate copy put subset 0's endpoints at subset 1's
        /// slots. The 15-line WGSL reproducer and every variant tried: Plans/nvidia-d3d12-function-array-store-2026-10-27.md.
        /// Test: <c>FunctionArrayStore_SelectIndexInLoop_MatchesOracle</c>.
        /// </para>
        /// <para>
        /// Only such stores take it: an index the compiler can resolve after unrolling (a loop counter) must stay
        /// foldable, or the array could no longer live in registers. Loads at such an index were read correctly.
        /// </para>
        /// </summary>
        protected string FunctionArrayIndex(LoadElementAddress lea, Value source, string indexExpr)
        {
            var src = source.Resolve();
            if (src is NewView view) src = view.Pointer.Resolve();
            if (src is not Alloca { AddressSpace: MemoryAddressSpace.Local }) return indexExpr;
            return OpaqueZeroIndex(lea, indexExpr);
        }

        /// <summary>
        /// <paramref name="indexExpr"/> plus <c>_ilgpu_oz</c> when <paramref name="lea"/> (an element address into a
        /// function-scope array) is a store target at a constant-choice index; otherwise the index unchanged.
        /// </summary>
        protected string OpaqueZeroIndex(LoadElementAddress lea, string indexExpr)
        {
            if (!IsConstantChoice(lea.Offset)) return indexExpr;
            bool stored = false;
            foreach (var use in lea.Uses)
                if (use.Resolve() is Store st && st.Target.Resolve() == lea) { stored = true; break; }
            if (!stored) return indexExpr;
            System.Threading.Interlocked.Exchange(ref _baseArgs.OpaqueZero[0], 1);
            return $"(i32({indexExpr}) + _ilgpu_oz)";
        }

        /// <summary>
        /// An index that is one of a few constants: past conversions and arithmetic with a constant operand, a select
        /// (<see cref="Predicate"/>) of two constants or a phi of constants (an if/else that picks a constant).
        /// </summary>
        private static bool IsConstantChoice(Value index)
        {
            var v = index.Resolve();
            for (int guard = 0; guard < 16; guard++)
            {
                if (v is ConvertValue cv) { v = cv.Value.Resolve(); continue; }
                if (v is BinaryArithmeticValue b
                    && b.Kind is BinaryArithmeticKind.Add or BinaryArithmeticKind.Sub or BinaryArithmeticKind.Mul)
                {
                    var l = b.Left.Resolve();
                    var r = b.Right.Resolve();
                    if (r is PrimitiveValue) { v = l; continue; }
                    if (l is PrimitiveValue) { v = r; continue; }
                    return false;
                }
                break;
            }
            if (v is Predicate p)
                return p.TrueValue.Resolve() is PrimitiveValue && p.FalseValue.Resolve() is PrimitiveValue;
            if (v is PhiValue phi)
            {
                if (phi.Nodes.Length == 0) return false;
                foreach (var n in phi.Nodes)
                    if (n.Resolve() is not PrimitiveValue) return false;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Generates code for a SubViewValue (`view.SubView(offset, length)`).
        /// </summary>
        /// <remarks>
        /// SubView is a logical alias of its source view: the runtime semantics are
        /// "same backing buffer, indexes shifted by <c>offset</c>, length capped at
        /// <c>length</c>." In WGSL we cannot create a sub-buffer pointer with a
        /// baked-in offset (storage buffers are bound as <c>array&lt;T&gt;</c> at
        /// fixed bindings; pointer arithmetic only exists via <c>&amp;buf[idx]</c>
        /// for a SPECIFIC index, not a base-offset reference).
        ///
        /// Codegen strategy:
        /// - Emit a <c>let</c> binding that aliases the SubView variable to the
        ///   SOURCE view's variable (no separate buffer; no offset baked in).
        /// - The kernel generator's <c>LoadElementAddress</c> override walks the
        ///   <c>SubViewValue</c> chain in IR via <c>value.Source.Resolve()</c> and
        ///   accumulates the SubView offsets into the LEA's index expression at
        ///   the use site. <c>&amp;subView[idx]</c> becomes
        ///   <c>&amp;underlyingSource[(svOffset1 + svOffset2 + ... + idx)]</c>.
        ///
        /// Result: SubView is "transparent" at codegen — it occupies its own IR
        /// node so the visitor doesn't throw, but produces no per-SubView buffer.
        /// All offset arithmetic happens at the LEA / Load / Store sites that
        /// actually index into the buffer.
        ///
        /// <c>.Length</c> of a SubView never reaches <c>GenerateCode(GetViewLength)</c>:
        /// <c>IRBuilder.CreateGetViewLength</c> folds it to the SubView's own length
        /// operand (2026-10-25; before that this alias made it emit
        /// <c>arrayLength(&amp;let)</c>, invalid WGSL, for the SOURCE view's length).
        /// </remarks>
        public virtual void GenerateCode(global::ILGPU.IR.Values.SubViewValue value)
        {
            var target = Load(value);
            var source = Load(value.Source);

            // Alias the SubView's variable to the source view. The actual offset
            // is applied at indexing sites by walking value.Source.Resolve() through
            // the SubView chain. Emit a comment so generated WGSL is self-documenting.
            declaredVariables.Add(target.Name);
            if (IsStateMachineActive)
            {
                VariableBuilder.AppendLine($"    let {target.Name} = {source}; // subView (offset applied at LEA, hoisted)");
            }
            else
            {
                AppendLine($"let {target.Name} = {source}; // subView (offset applied at LEA)");
            }
        }

        /// <summary>
        /// Base implementation: aliases a view of shared memory to the shared array name, otherwise binds the view
        /// to its pointer with <c>let</c> (hoisted while the state machine is active).
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.NewView value)
        {
            var target = Load(value);
            var source = Load(value.Pointer);
            // Detect shared memory by checking if the resolved source name
            // matches any shared variable name from SharedMemoryVarNames.
            bool isSharedSource = false;
            foreach (var kvp in _baseArgs.SharedMemoryVarNames)
            {
                if (kvp.Value.Name == source.Name)
                {
                    isSharedSource = true;
                    break;
                }
            }

            if (isSharedSource)
            {
                // For shared memory: alias the target to the source array name (no WGSL emission).
                // LoadElementAddress will then directly produce &shared_0[idx].
                valueVariables[value] = new Variable(source.Name, source.Type);
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[DIAG-NEWVIEW-SHARED] Aliased {target} -> {source.Name} (no WGSL emit)");
            }
            else
            {
                // For non-shared buffer sources: emit a let binding to alias the pointer.
                // CRITICAL: if a state machine is active, the let must be hoisted to
                // function scope (VariableBuilder) so it's accessible across all case
                // blocks. Without hoisting, v_22 declared in case 3 is unresolved in case 5.
                declaredVariables.Add(target.Name);
                if (IsStateMachineActive)
                {
                    VariableBuilder.AppendLine($"    let {target.Name} = {source}; // newView (hoisted)");
                }
                else
                {
                    AppendLine($"let {target.Name} = {source}; // newView");
                }
            }
        }

        /// <summary>
        /// Generates code for GetViewLength (ArrayView.Length).
        /// Base implementation emits a comment; override in kernel generator
        /// to emit arrayLength(&amp;paramN) for storage buffer bindings.
        /// </summary>
        public virtual void GenerateCode(global::ILGPU.IR.Values.GetViewLength value)
        {
            var target = Load(value);
            var source = Load(value.View);
            Declare(target);
            // In non-kernel contexts (helper functions), length might
            // not be directly available. For kernel params, the kernel
            // function generator overrides this.
            string lengthType = value.LengthType == BasicValueType.Int64 ? "i64" : "i32";
            AppendLine($"{target} = {lengthType}(arrayLength(&{source}));");
        }

        /// <summary>
        /// Field addresses spanning several flattened fields (a nested struct inside a struct element, e.g. <c>buf[i].Inner</c>):
        /// WGSL structs are flattened (every leaf a field_N), so there is no pointer to the nested struct. Such an address is
        /// kept as (struct expression, first flattened field, field count); loads assemble the nested value from its fields,
        /// stores scatter it, and a field address inside it offsets into it. Before 5.4.15-local.3 it became
        /// <c>&amp;(*p).field_K</c> (one leaf) and the load <c>let v : struct_N = *v_K;</c>: invalid WGSL (found by
        /// BackendTestBase.VectorAccess's 20-byte struct). Vec4Base: the struct expression is a WGSL vec4 (a 16-byte 4-lane
        /// struct forced to vec4 by <see cref="WGSLTypeGenerator.ForceVec4Element"/>), so its flattened field k is the lane
        /// .x/.y/.z/.w, not .field_k.
        /// </summary>
        protected readonly Dictionary<string, (string Base, int Start, int Span, bool Vec4Base)> _spanFieldAddrs = new();

        /// <summary>
        /// Field addresses INTO a vec4-forced struct element (<c>s[i].X = v</c> on a 16-byte struct that an AsAligned16 view in
        /// the kernel made a vec4&lt;f32&gt;): the address name maps to the lane reference <c>(*p).x</c>. WGSL forbids the address
        /// of a vector component (<c>let q = &amp;(*p).x;</c> is "cannot take the address of a vector component"), so no pointer
        /// is emitted: loads and stores through the address use the lane reference itself. Before this the address was
        /// <c>&amp;(*p).field_0</c> on the vec4, invalid WGSL (Tuvok's 16-byte shared-memory GEMM, 2026-11-29). Scalar elements
        /// of a vec4-packed shared array (<c>s[i &gt;&gt; 2u][i &amp; 3]</c>) are kept here too.
        /// </summary>
        protected readonly Dictionary<string, string> _vecLaneAddrs = new();

        /// <summary>
        /// 4-lane elements of a vec4-packed shared array (<see cref="WGSLTypeGenerator.MarkVec4SharedAlloca"/>) whose scalar
        /// index is not known to be a multiple of 4 (a sub view at a run-time offset): no vec4 is known to hold one, so the
        /// address is (shared variable, scalar index of lane 0) and loads, stores and field addresses go lane by lane.
        /// </summary>
        protected readonly Dictionary<string, (string Var, string ScalarIndex)> _vec4CompositeAddrs = new();

        /// <summary>Lane <paramref name="k"/> of a composite address (see <see cref="_vec4CompositeAddrs"/>).</summary>
        protected string CompositeLane((string Var, string ScalarIndex) address, int k)
        {
            string index = k == 0 ? address.ScalarIndex : $"(({address.ScalarIndex}) + {k})";
            return _scalarBackedShared.Contains(address.Var) ? $"{address.Var}[{index}]" : $"{address.Var}[({index}) >> 2u][({index}) & 3]";
        }

        /// <summary>Vec4-packed shared arrays declared as scalar arrays (WebGPUBackend.ScalarBackedVec4Shared).</summary>
        protected readonly HashSet<string> _scalarBackedShared = new();

        /// <summary>The WGSL accessor of flattened field <paramref name="k"/>: a lane swizzle on a vec4-forced struct.</summary>
        protected static string FieldAccessor(bool vec4Base, int k) =>
            vec4Base ? "xyzw"[k].ToString() : "field_" + k;

        /// <summary>
        /// Handles <paramref name="value"/> when it spans several flattened fields, is a field inside such an address
        /// (see <see cref="_spanFieldAddrs"/>), or addresses a lane of a vec4-forced struct (see <see cref="_vecLaneAddrs"/>).
        /// Returns false for an ordinary single-field address.
        /// </summary>
        protected bool TrySpanFieldAddress(LoadFieldAddress value)
        {
            var target = Load(value);
            var source = Load(value.Source);
            string baseExpr;
            int start;
            bool vec4Base;
            if (_vec4CompositeAddrs.TryGetValue(source.Name, out var composite))
            {
                if (value.FieldSpan.Span > 1)
                    throw new NotSupportedException(
                        $"WebGPU backend: a nested multi-lane field of a 16-byte element of shared memory at an offset that is " +
                        $"not a multiple of 16 bytes (in method '{Method?.Name}'); align the view (a multiple of 4 elements).");
                _vecLaneAddrs[target.Name] = CompositeLane(composite, value.FieldSpan.Index);
                return true;
            }
            if (_spanFieldAddrs.TryGetValue(source.Name, out var parent))
            {
                baseExpr = parent.Base;
                start = parent.Start + value.FieldSpan.Index;
                vec4Base = parent.Vec4Base;
            }
            else if (!IsIndexType(value.Source.Type)
                && (value.FieldSpan.Span > 1 || IsVec4ElementPointer(value.Source)))
            {
                baseExpr = _localAllocaVarNames.Contains(source.Name) ? source.Name : $"(*{source})";
                start = value.FieldSpan.Index;
                vec4Base = IsVec4ElementPointer(value.Source);
            }
            else
                return false;
            if (value.FieldSpan.Span > 1)
            {
                _spanFieldAddrs[target.Name] = (baseExpr, start, value.FieldSpan.Span, vec4Base);
                return true;
            }
            if (vec4Base)
            {
                _vecLaneAddrs[target.Name] = $"{baseExpr}.{FieldAccessor(true, start)}";
                return true;
            }
            AppendLine($"let {target.Name} = &{baseExpr}.field_{start};");
            return true;
        }

        /// <summary>True if <paramref name="pointer"/> points to a struct that is emitted as a WGSL vec4.</summary>
        private bool IsVec4ElementPointer(Value pointer) =>
            pointer.Type is global::ILGPU.IR.Types.PointerType ptr && TypeGenerator.IsVec4Element(ptr.ElementType);

        /// <summary>A load through a spanning field address: the nested value built from its flattened fields.</summary>
        protected bool TrySpanLoad(global::ILGPU.IR.Values.Load loadVal)
        {
            var source = Load(loadVal.Source);
            if (_vecLaneAddrs.TryGetValue(source.Name, out var lane))
            {
                var laneTarget = Load(loadVal);
                Declare(laneTarget);
                AppendLine($"{laneTarget} = {lane};");
                return true;
            }
            if (_vec4CompositeAddrs.TryGetValue(source.Name, out var composite))
            {
                var compositeTarget = Load(loadVal);
                Declare(compositeTarget);
                AppendLine($"{compositeTarget} = {TypeGenerator[loadVal.Type]}({CompositeLane(composite, 0)}, {CompositeLane(composite, 1)}, " +
                    $"{CompositeLane(composite, 2)}, {CompositeLane(composite, 3)});");
                return true;
            }
            if (!_spanFieldAddrs.TryGetValue(source.Name, out var span))
                return false;
            var target = Load(loadVal);
            Declare(target);
            var fields = new System.Text.StringBuilder();
            for (int k = 0; k < span.Span; k++)
            {
                if (k > 0) fields.Append(", ");
                fields.Append($"{span.Base}.{FieldAccessor(span.Vec4Base, span.Start + k)}");
            }
            AppendLine($"{target} = {TypeGenerator[loadVal.Type]}({fields});");
            return true;
        }

        /// <summary>A store through a spanning field address: the value's fields written to the flattened fields.</summary>
        protected bool TrySpanStore(global::ILGPU.IR.Values.Store storeVal)
        {
            var address = Load(storeVal.Target);
            if (_vecLaneAddrs.TryGetValue(address.Name, out var lane))
            {
                AppendLine($"{lane} = {Load(storeVal.Value)};");
                return true;
            }
            if (_vec4CompositeAddrs.TryGetValue(address.Name, out var composite))
            {
                var element = Load(storeVal.Value);
                for (int k = 0; k < 4; k++)
                    AppendLine($"{CompositeLane(composite, k)} = {element}.{FieldAccessor(true, k)};");
                return true;
            }
            if (!_spanFieldAddrs.TryGetValue(address.Name, out var span))
                return false;
            var val = Load(storeVal.Value);
            bool vec4 = TypeGenerator.IsVec4Element(storeVal.Value.Type);
            for (int k = 0; k < span.Span; k++)
                AppendLine($"{span.Base}.{FieldAccessor(span.Vec4Base, span.Start + k)} = {val}.{FieldAccessor(vec4, k)};");
            return true;
        }

        /// <summary>
        /// Emits a pointer to a structure field: <c>&amp;v.field_N</c> for local alloca vars, otherwise
        /// <c>&amp;(*p).field_N</c> (x/y/z on index types); spanning and vec4-lane addresses go through
        /// <see cref="TrySpanFieldAddress"/>.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LoadFieldAddress value)
        {
            if (TrySpanFieldAddress(value))
                return;
            var target = Load(value);
            var source = Load(value.Source);
            AppendIndent();
            Builder.Append("let ");
            Builder.Append(target.Name);
            Builder.Append(" = ");

            string fieldName = $"field_{value.FieldSpan.Index}";
            if (IsIndexType(value.Source.Type))
            {
                fieldName = value.FieldSpan.Index switch
                {
                    0 => "x",
                    1 => "y",
                    2 => "z",
                    _ => fieldName
                };
            }

            // Local alloca variables are WGSL 'var' value types — use &source.field, not &(*source).field
            if (_localAllocaVarNames.Contains(source.Name))
                Builder.Append($"&{source}.{fieldName};");
            else
                Builder.Append($"&(*{source}).{fieldName};");
            Builder.AppendLine();
        }

        /// <summary>Emits nothing; allocations are declared up front by <c>SetupAllocations</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(Alloca value)
        {
            // Already handled in SetupAllocations
        }

        /// <summary>
        /// Declares a WGSL local <c>var</c> array sized by the product of the constant dimensions (hoisted to
        /// function scope while the state machine is active).
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.NewArray value)
        {
            // NewArray creates a local array — declare it
            string arrayType = $"array<{TypeGenerator[value.Type.ElementType]}, {SpawnDev.ILGPU.CodeGen.LocalArrays.DeclaredLength(value)}>";
            string arrayName = $"local_arr_{_localArrayCounter++}";
            var target = Load(value);
            _allocaArrayNames[target.Name] = arrayName;
            if (IsStateMachineActive)
            {
                VariableBuilder.AppendLine($"    var {arrayName} : {arrayType};");
                // declared once for the whole function: a new array in every pass of a loop starts at zero
                if (_localArrays.IsCreatedInLoop(value))
                    AppendLine($"{arrayName} = {arrayType}();");
            }
            else
            {
                // zero every time the declaration is reached, also in a loop
                AppendLine($"var {arrayName} : {arrayType};");
            }
        }

        private readonly SpawnDev.ILGPU.CodeGen.LocalArrays _localArrays = new();

        /// <summary>Emits the length of an array created in the kernel, a compile-time constant.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.GetArrayLength value)
        {
            var target = Load(value);
            Declare(target);
            AppendLine($"{target} = {SpawnDev.ILGPU.CodeGen.LocalArrays.Length(value)};");
        }

        /// <summary>
        /// Emits <c>let v = &amp;array[index];</c> for a local array element, or <c>&amp;alloca</c> when the array is a
        /// scalarized single-element alloca.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.LoadArrayElementAddress value)
        {
            var target = Load(value);
            var arraySource = Load(value.ArrayValue);
            string indexVar = SpawnDev.ILGPU.CodeGen.LocalArrays.Index(value, index => Load(index).ToString());
            string arrayName = _allocaArrayNames.TryGetValue(arraySource.Name, out var name)
                ? name : arraySource.Name;

            // Scalarized-alloca path: ILGPU IR optimizes single-element array
            // allocations (e.g. `LocalMemory.Allocate<int>(1)`) into scalar
            // allocations - `Alloca.IsArrayAllocation` returns false, the alloca
            // is declared as `var v_5 : i32` and `NewView` aliases it with
            // `let v_7 = v_5;` (value copy). The default codegen below would
            // then emit `&v_7[v_8]` which WGSL rejects with "cannot index type
            // 'i32'". Detect the pattern by walking the IR: if ArrayValue is
            // a NewView wrapping a scalar Alloca (IsSimpleAllocation), the
            // "array" is a single scalar storage and the index must be 0.
            // Emit a direct address-of the alloca's var, skipping the indexing.
            // Fixes WebGPUTests.NoHelperOutLikeAllocaTest reported by Captain
            // on the GitHub Pages live demo 2026-04-25.
            if (TryGetScalarizedAllocaName(value.ArrayValue, out var scalarAllocaName))
            {
                AppendIndent();
                Builder.Append($"let {target.Name} = &{scalarAllocaName};");
                Builder.AppendLine();
                return;
            }

            // Emit a WGSL pointer: let v_N = &array[index];
            AppendIndent();
            Builder.Append($"let {target.Name} = &{arrayName}[{indexVar}];");
            Builder.AppendLine();
        }

        /// <summary>
        /// True when <paramref name="arrayValue"/> traces back via NewView to a
        /// scalar (IsSimpleAllocation) Alloca that this codegen has registered as a
        /// local-alloca var. Outputs the alloca's WGSL variable name on success.
        /// Used by `LoadArrayElementAddress` to skip array indexing when the IR
        /// has scalarized the underlying storage to a single element.
        /// </summary>
        private bool TryGetScalarizedAllocaName(
            global::ILGPU.IR.Value arrayValue,
            out string allocaVarName)
        {
            allocaVarName = string.Empty;
            // Walk: arrayValue should resolve to a NewView whose Pointer
            // resolves to an Alloca with IsSimpleAllocation = true.
            if (arrayValue.Resolve() is not global::ILGPU.IR.Values.NewView newView)
                return false;
            if (newView.Pointer.Resolve() is not global::ILGPU.IR.Values.Alloca alloca)
                return false;
            if (!alloca.IsSimpleAllocation)
                return false;
            // Look up the alloca's WGSL variable name from valueVariables;
            // SetupAllocations registered it under the Alloca IR node's identity.
            if (!valueVariables.TryGetValue(alloca, out var allocaVar))
                return false;
            allocaVarName = allocaVar.Name;
            return true;
        }

        // Constants
        /// <summary>
        /// Emits a constant. Emulated f64 constants use <c>f64_from_ieee754_bits(lo, hi)</c>, emulated i64
        /// constants reference a deduplicated module-scope <c>_c_i64_N</c> const, and Inf/NaN go through
        /// runtime helper functions since WGSL cannot const-evaluate non-finite values.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(PrimitiveValue value)
        {
            var target = Load(value);
            var type = TypeGenerator[value.Type];
            Declare(target);

            // Check if we need emulation for this constant
            bool isEmulatedF64 = Backend.EnableF64Emulation && value.BasicValueType == BasicValueType.Float64;
            bool isEmulatedI64 = Backend.EnableI64Emulation && value.BasicValueType == BasicValueType.Int64;

            if (isEmulatedF64)
            {
                // CRITICAL FIX: Use IEEE-754 bits to preserve full 64-bit precision!
                // Casting to float loses precision (24-bit mantissa vs 52-bit)
                // Instead, we pass the raw 64-bit representation as two u32 values
                double doubleVal = value.Float64Value;
                ulong bits = BitConverter.DoubleToUInt64Bits(doubleVal);
                uint lo = (uint)(bits & 0xFFFFFFFF);
                uint hi = (uint)(bits >> 32);
                AppendLine($"{target} = f64_from_ieee754_bits({lo}u, {hi}u);");
                return;
            }

            if (isEmulatedI64)
            {
                // For emu_i64 emulation, we need to split the 64-bit value into two 32-bit parts.
                // Deduplicate via module-scope const: repeated values (e.g., INT32_MIN, 0)
                // reference a single const declaration instead of re-emitting the literal.
                long longVal = value.Int64Value;
                uint lo = (uint)(longVal & 0xFFFFFFFF);
                uint hi = (uint)((ulong)longVal >> 32);
                var key = (lo, hi);
                var constants = _baseArgs.I64Constants;
                if (!constants.TryGetValue(key, out var constName))
                {
                    constName = $"_c_i64_{constants.Count}";
                    constants[key] = constName;
                }
                AppendLine($"{target} = {constName};");
                return;
            }

            string valStrStd = value.BasicValueType switch
            {
                BasicValueType.Int1 => value.Int1Value ? "true" : "false",
                BasicValueType.Int8 => value.Int8Value.ToString(),
                BasicValueType.Int16 => value.Int16Value.ToString(),
                BasicValueType.Int32 => value.Int32Value.ToString(),
                BasicValueType.Int64 => value.Int64Value.ToString(),
                BasicValueType.Float16 => FormatFloat((float)value.Float16Value),
                BasicValueType.BFloat16 => FormatFloat((float)value.BFloat16Value),
                BasicValueType.Float8E4M3 => FormatFloat((float)value.Float8E4M3Value),
                BasicValueType.Float8E5M2 => FormatFloat((float)value.Float8E5M2Value),
                BasicValueType.Float4E2M1 => FormatFloat((float)value.Float4E2M1Value),
                BasicValueType.QInt4 => ((int)value.QInt4Value).ToString(), // packed 4-bit -> sign-extended i32
                BasicValueType.Float32 => FormatFloat(value.Float32Value),
                BasicValueType.Float64 => FormatFloat((float)value.Float64Value),
                _ => "0"
            };

            if (value.BasicValueType != BasicValueType.Int1)
            {
                AppendLine($"{target} = {type}({valStrStd});");
            }
            else
            {
                AppendLine($"{target} = {valStrStd};");
            }
        }

        private string FormatFloat(float value)
        {
            // Inf / NaN have no WGSL literal form. WGSL's const-evaluator
            // ALSO refuses to materialise non-finite values from a const
            // bitcast: `bitcast<f32>(0x7F800000u)` is a const-expression that
            // would evaluate to +Inf, and the spec rejects shader creation if
            // a const-expression yields a non-finite value. So we cannot
            // simply emit `bitcast<f32>(...)` for the literal - Chrome rejects
            // the shader at pipeline creation ("Invalid ComputePipeline").
            //
            // Workaround: route through a tiny WGSL helper function. Function
            // calls are not const-evaluated, so the bitcast happens at
            // runtime and the +Inf / -Inf / NaN value is materialised inside
            // the function body (which is a non-const context where bitcast
            // to non-finite f32 is permitted). The helpers are declared once
            // in WGSLEmulationLibrary and trimmed in if any kernel actually
            // references an Inf or NaN literal.
            //
            // Pre-fix this branch substituted +Inf with 3.402823e+38
            // (= float.MaxValue), which silently broke any kernel that
            // compared against +Inf - notably IsInf, where
            // (x == +Inf || x == -Inf) became (x == MaxValue || x == -MaxValue),
            // returning 0 for actually-infinite x. See
            // _DevComms/SpawnDev.ILGPU/data-to-geordi-isinf-wgsl-glsl-codegen-bug-2026-04-28.md.
            if (float.IsPositiveInfinity(value)) return "_f32_pos_inf()";
            if (float.IsNegativeInfinity(value)) return "_f32_neg_inf()";
            if (float.IsNaN(value)) return "_f32_qnan()";

            // float.MaxValue / float.MinValue exceed what the WGSL parser
            // can represent as a decimal literal.  Use bitcast instead.
            // (These ARE finite f32 values so const-bitcast is permitted.)
            if (value == float.MaxValue || value == float.MinValue ||
                value == -float.MaxValue)
            {
                uint bits = BitConverter.SingleToUInt32Bits(value);
                return $"bitcast<f32>(0x{bits:X8}u)";
            }

            // -0: "-0.0" (the negation of 0.0) and even a const bitcast<f32>(0x80000000u) came out +0 (folded on the way
            // to D3D; Tuvok 2026-11-09, measured on WebGPU) - through the runtime-zero helper like the Inf/NaN literals
            if (value == 0f && float.IsNegative(value))
                return "_f32_neg_zero()";

            var str = value.ToString("G9", System.Globalization.CultureInfo.InvariantCulture);
            if (!str.Contains('.') && !str.Contains('e') && !str.Contains('E'))
                str += ".0";
            return str;
        }

        /// <summary>Emits the zero value of the type, <c>T()</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(NullValue value)
        {
            var target = Load(value);
            Declare(target);
            AppendLine($"{target} = {target.Type}(); // null");
        }

        /// <summary>Emits <c>workgroupBarrier(); storageBarrier();</c> for a group-level barrier; other kinds emit nothing.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.Barrier value)
        {
            if (value.Kind == global::ILGPU.IR.Values.BarrierKind.GroupLevel)
            {
                AppendLine("workgroupBarrier();");
                AppendLine("storageBarrier();");
            }
        }

        /// <summary>WGSL has no strings; emits the string as a comment when <c>WebGPUBackend.EmitDebugStrings</c> is set.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(StringValue value)
        {
            if (WebGPUBackend.EmitDebugStrings)
                AppendLine($"// String: {value.String}");
        }

        // Phi
        /// <summary>Declares the phi's variable; branches emit the incoming assignments.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(PhiValue value)
        {
            var target = Load(value);
            Declare(target);
        }

        // Structures
        /// <summary>Emits a WGSL struct constructor with one argument per field.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(StructureValue value)
        {
            var target = Load(value);
            Declare(target);
            var sb = new StringBuilder();
            sb.Append($"{target} = {target.Type}(");
            for (int i = 0; i < value.Count; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(Load(value[i]));
            }
            sb.Append(");");
            AppendLine(sb.ToString());
        }

        /// <summary>
        /// Base implementation: reads one structure field (<c>field_N</c>, or a swizzle on index types and vec4
        /// elements).
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GetField value)
        {
            var target = Load(value);
            var source = Load(value.ObjectValue);
            Declare(target);

            string fieldName = $"field_{value.FieldSpan.Index}";
            // Index types (vec2/vec3<i32>) and AsAligned16-forced vec4<f32> struct elements
            // access their lanes by swizzle, not field_N. Index types never have a field 3, so
            // the `3 => "w"` case is inert for them and only serves the vec4 element case.
            if (IsIndexType(value.ObjectValue.Type) || TypeGenerator.IsVec4Element(value.ObjectValue.Type))
            {
                fieldName = value.FieldSpan.Index switch
                {
                    0 => "x",
                    1 => "y",
                    2 => "z",
                    3 => "w",
                    _ => fieldName
                };
            }

            AppendLine($"{target} = {source}.{fieldName};");
        }

        /// <summary>
        /// Base implementation: copies the source structure and assigns one field (<c>field_N</c>, or a swizzle
        /// on index types and vec4 elements).
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(SetField value)
        {
            var target = Load(value);
            var source = Load(value.ObjectValue);
            var fieldValue = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {source};");

            string fieldName = $"field_{value.FieldSpan.Index}";
            // See GetField: Index types and AsAligned16-forced vec4<f32> elements swizzle lanes.
            if (IsIndexType(value.ObjectValue.Type) || TypeGenerator.IsVec4Element(value.ObjectValue.Type))
            {
                fieldName = value.FieldSpan.Index switch
                {
                    0 => "x",
                    1 => "y",
                    2 => "z",
                    3 => "w",
                    _ => fieldName
                };
            }

            AppendLine($"{target}.{fieldName} = {fieldValue};");
        }

        /// <summary>
        /// True when <paramref name="type"/> looks like an ILGPU Index1D/2D/3D type (by type name), whose
        /// fields map to the WGSL swizzles x, y, z.
        /// </summary>
        /// <param name="type">The IR type.</param>
        /// <returns>True for an index type.</returns>
        protected bool IsIndexType(TypeNode type)
        {
            var typeName = type.ToString();
            return typeName.Contains("Index") &&
                   (typeName.Contains("1D") || typeName.Contains("2D") || typeName.Contains("3D"));
        }

        // Device Constants
        /// <summary>Base implementation emits the group index, <c>i32(group_id.x/y/z)</c>; the kernel generator overrides it.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GridIndexValue value)
        {
            var target = Load(value);
            Declare(target);
            string dim = value.Dimension switch
            {
                DeviceConstantDimension3D.X => "x",
                DeviceConstantDimension3D.Y => "y",
                DeviceConstantDimension3D.Z => "z",
                _ => "x"
            };
            AppendLine($"{target} = i32(group_id.{dim});");
        }

        /// <summary>Emits the thread index within the group, <c>i32(local_id.x/y/z)</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GroupIndexValue value)
        {
            var target = Load(value);
            Declare(target);
            string dim = value.Dimension switch
            {
                DeviceConstantDimension3D.X => "x",
                DeviceConstantDimension3D.Y => "y",
                DeviceConstantDimension3D.Z => "z",
                _ => "x"
            };
            AppendLine($"{target} = i32(local_id.{dim});");
        }

        /// <summary>
        /// Base implementation emits <c>i32(num_workgroups.x/y/z)</c> (number of groups, not threads); the kernel
        /// generator overrides it.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GridDimensionValue value)
        {
            var target = Load(value);
            Declare(target);
            string dim = value.Dimension switch
            {
                DeviceConstantDimension3D.X => "x",
                DeviceConstantDimension3D.Y => "y",
                DeviceConstantDimension3D.Z => "z",
                _ => "x"
            };
            // GridDimensionValue = Grid.DimX (number of workgroups in dimension, NOT total threads).
            // In WebGPU WGSL this is num_workgroups.x.
            // The previous code multiplied by workgroup_size, erroneously computing total thread count,
            // which caused GridStrideLoopStride = Grid.DimX * Group.DimX to be 64x too large.
            AppendLine($"{target} = i32(num_workgroups.{dim});");
        }


        /// <summary>Base implementation emits <c>i32(workgroup_size.x/y/z)</c>; the kernel generator overrides it.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GroupDimensionValue value)
        {
            var target = Load(value);
            Declare(target);
            string dim = value.Dimension switch
            {
                DeviceConstantDimension3D.X => "x",
                DeviceConstantDimension3D.Y => "y",
                DeviceConstantDimension3D.Z => "z",
                _ => "x"
            };
            AppendLine($"{target} = i32(workgroup_size.{dim});");
        }

        /// <summary>
        /// Emits the warp size: <c>subgroup_size</c> when subgroups are available, otherwise
        /// <c>workgroup_size.x</c>.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(WarpSizeValue value)
        {
            var target = Load(value);
            Declare(target);
            if (HasSubgroups)
                AppendLine($"{target} = i32(subgroup_size);");
            else
                AppendLine($"{target} = i32(workgroup_size.x);");
        }

        /// <summary>
        /// Emits the lane index: <c>subgroup_invocation_id</c> when subgroups are available, otherwise
        /// <c>local_index % workgroup_size.x</c>.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LaneIdxValue value)
        {
            var target = Load(value);
            Declare(target);
            if (HasSubgroups)
                AppendLine($"{target} = i32(subgroup_invocation_id);");
            else
                AppendLine($"{target} = i32(local_index % workgroup_size.x);");
        }

        // Control Flow
        /// <summary>Emits <c>return;</c> or <c>return value;</c>.</summary>
        /// <param name="value">The IR return terminator.</param>
        public virtual void GenerateCode(ReturnTerminator value)
        {
            // WGSL supports `return;` anywhere - inside loops, switch cases, etc.
            // Always emit `return;` for void returns. For non-void returns, assign
            // the return variable first (state machine reads it after the loop).
            //
            // Previously, state machine mode emitted `break;` which only exits the
            // innermost loop - NOT the function. This caused `return` inside for-loops
            // to fall through to code after the loop instead of exiting the kernel.
            // A non-void return always returns its value directly: a bare `return;` in a
            // function with a return type is invalid WGSL, and assigning _ilgpu_return_val
            // first is pointless when the function exits right here.
            if (value.IsVoidReturn)
            {
                AppendLine("return;");
            }
            else
            {
                var retVal = Load(value.ReturnValue);
                AppendLine($"return {retVal};");
            }
        }

        /// <summary>State-machine branch: pushes phi values and sets <c>current_block</c> to the target.</summary>
        /// <param name="branch">The IR branch.</param>
        public virtual void GenerateCode(UnconditionalBranch branch)
        {
            EmitPhiAssignments(branch.BasicBlock, branch.Target);
            int targetIdx = GetBlockIndex(branch.Target);
            AppendLine($"current_block = {targetIdx};");
            EmitStateMachineContinue();
        }

        /// <summary>
        /// State-machine branch: emits an if/else whose arms push phi values and set <c>current_block</c>.
        /// </summary>
        /// <param name="branch">The IR branch.</param>
        public virtual void GenerateCode(IfBranch branch)
        {
            var cond = Load(branch.Condition);
            int trueIdx = GetBlockIndex(branch.TrueTarget);
            int falseIdx = GetBlockIndex(branch.FalseTarget);

            AppendLine($"if ({cond}) {{");
            PushIndent();
            EmitPhiAssignments(branch.BasicBlock, branch.TrueTarget);
            AppendLine($"current_block = {trueIdx};");
            PopIndent();
            AppendLine("} else {");
            PushIndent();
            EmitPhiAssignments(branch.BasicBlock, branch.FalseTarget);
            AppendLine($"current_block = {falseIdx};");
            PopIndent();
            AppendLine("}");
            EmitStateMachineContinue();
        }

        /// <summary>
        /// State-machine branch: emits a WGSL <c>switch</c> whose cases push phi values and set <c>current_block</c>.
        /// </summary>
        /// <param name="branch">The IR branch.</param>
        public virtual void GenerateCode(SwitchBranch branch)
        {
            var selector = Load(branch.Condition);
            AppendLine($"switch ({selector}) {{");
            PushIndent();

            for (int i = 0; i < branch.NumCasesWithoutDefault; i++)
            {
                var target = branch.GetCaseTarget(i);
                int targetIdx = GetBlockIndex(target);
                AppendLine($"case {i}: {{");
                PushIndent();
                EmitPhiAssignments(branch.BasicBlock, target);
                AppendLine($"current_block = {targetIdx};");
                PopIndent();
                AppendLine("}");
            }

            int defaultIdx = GetBlockIndex(branch.DefaultBlock);
            AppendLine("default: {");
            PushIndent();
            EmitPhiAssignments(branch.BasicBlock, branch.DefaultBlock);
            AppendLine($"current_block = {defaultIdx};");
            PopIndent();
            AppendLine("}");

            PopIndent();
            AppendLine("}");
            EmitStateMachineContinue();
        }

        /// <summary>
        /// Emits the phi copies for the edge <paramref name="sourceBlock"/> to <paramref name="targetBlock"/>
        /// as one parallel copy (see <see cref="EmitPhiCopies"/>).
        /// </summary>
        /// <param name="sourceBlock">The predecessor block.</param>
        /// <param name="targetBlock">The block whose phis receive values.</param>
        protected void EmitPhiAssignments(BasicBlock sourceBlock, BasicBlock targetBlock)
        {
            var copies = new List<(Variable Target, Variable Source)>();
            var viewCopies = new List<(string Target, string Source)>();
            foreach (var valueEntry in targetBlock)
            {
                if (valueEntry.Value is PhiValue phi)
                {
                    var srcValue = phi.GetValue(sourceBlock);
                    if (srcValue == null) continue;
                    if (TryAddChosenViewPhiCopies(phi, srcValue, viewCopies)) continue;
                    copies.Add((Load(phi), Load(srcValue)));
                }
            }
            EmitPhiCopies(copies, viewCopies, LoopEntryGuards(sourceBlock, targetBlock));
        }

        /// <summary>
        /// The opaque zero for <see cref="WebGPUBackend.GuardAppleCompiler"/> in <paramref name="body"/>, as a u32 expression (null: this
        /// body takes none). <paramref name="body"/> is the method whose blocks are being written: the kernel generator also writes
        /// helper functions (the ones that take views), where <see cref="Method"/> is still the kernel and main's builtins are out of scope. The
        /// WORKGROUP number, not the thread's: WGSL's uniformity analysis rejects a barrier in a loop that depends on the
        /// thread id, and a zero read from a buffer does not help. A helper function has no builtins and reads a private
        /// variable, which that analysis also counts as non-uniform: a helper that synchronizes threads takes no guard.
        /// </summary>
        /// <param name="body">The method the loop belongs to.</param>
        protected virtual string? LoopEntryZero(Method body) => SynchronizesThreads(body, new HashSet<Method>()) ? null : "_ilgpu_lz";

        private static bool SynchronizesThreads(Method method, HashSet<Method> visited)
        {
            if (!visited.Add(method)) return false;
            // no IR body: an intrinsic. The group / warp reductions and scans are written with barriers or subgroup operations.
            if (!method.HasImplementation)
                return s_synchronizingIntrinsic.IsMatch(method.Name);
            foreach (var block in method.Blocks)
                foreach (var entry in block)
                {
                    if (entry.Value is BarrierOperation or ThreadValue or global::ILGPU.IR.Values.MemoryBarrier) return true;
                    if (entry.Value is MethodCall call && SynchronizesThreads(call.Target, visited)) return true;
                }
            return false;
        }

        private static readonly System.Text.RegularExpressions.Regex s_synchronizingIntrinsic = new(
            "Reduce|Scan|Broadcast|Barrier|Shuffle|Warp|SubGroup", System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.CultureInvariant);

        private Loops<ReversePostOrder, Forwards>? _guardLoops;
        private Method? _guardLoopsMethod;

        /// <summary>
        /// <see cref="WebGPUBackend.GuardAppleCompiler"/>: the variables that carry an emulated 64-bit integer into a loop over
        /// the edge <paramref name="source"/> to <paramref name="target"/>, and the zero to mix in; null when there is nothing to guard.
        /// </summary>
        protected (HashSet<string> Targets, string Zero)? LoopEntryGuards(BasicBlock source, BasicBlock target)
        {
            if (!Backend.GuardAppleCompiler) return null;
            // the kernel generator inlines helpers: the blocks' own method, not this generator's
            if (_guardLoopsMethod != target.Method) { _guardLoops = target.Method.Blocks.CreateCFG().CreateLoops(); _guardLoopsMethod = target.Method; }
            bool enters = false;
            foreach (var loop in _guardLoops!)
            {
                foreach (var header in loop.Headers)
                    if (header == target && !loop.Contains(source)) enters = true;
            }
            if (!enters) return null;
            HashSet<string>? names = null;
            foreach (var entry in target)
                if (entry.Value is PhiValue phi && TypeGenerator[phi.Type] is "emu_i64" or "emu_u64")
                    (names ??= new HashSet<string>()).Add(Load(phi).Name);
            return names != null && LoopEntryZero(target.Method) is { } zero ? (names, zero) : null;
        }

        /// <summary>
        /// A phi whose value is a VIEW chosen at run time has no WGSL variable of its own (WGSL has no pointer
        /// variables): the kernel generator lowers it to an element offset (and length) into its one root view and adds
        /// those copies for the edge here. Returns false for every other phi.
        /// </summary>
        /// <param name="phi">The phi.</param>
        /// <param name="source">Its operand for the edge.</param>
        /// <param name="viewCopies">(target variable, source expression) pairs to assign on the edge.</param>
        protected virtual bool TryAddChosenViewPhiCopies(PhiValue phi, Value source, List<(string Target, string Source)> viewCopies) => false;

        /// <summary>
        /// <see cref="EmitPhiCopies(List{ValueTuple{Variable, Variable}})"/> plus the offset / length copies of views chosen
        /// at run time. Their source expressions read the view variables of the SOURCE block (a loop can pass a view
        /// phi to itself), so every one is read into a <c>let</c> before anything on the edge is assigned.
        /// </summary>
        /// <param name="copies">(phi variable, value variable) pairs.</param>
        /// <param name="viewCopies">(target variable, source expression) pairs of views chosen at run time.</param>
        /// <param name="guarded">Targets that take the opaque zero (<see cref="LoopEntryGuards"/>).</param>
        protected void EmitPhiCopies(List<(Variable Target, Variable Source)> copies, List<(string Target, string Source)> viewCopies, (HashSet<string> Targets, string Zero)? guarded = null)
        {
            var staged = new string[viewCopies.Count];
            for (int i = 0; i < viewCopies.Count; i++)
            {
                staged[i] = $"_phi_copy_{_phiCopyTempCounter++}";
                AppendLine($"let {staged[i]} = {viewCopies[i].Source};");
            }
            EmitPhiCopies(copies, guarded);
            for (int i = 0; i < viewCopies.Count; i++)
                AppendLine($"{viewCopies[i].Target} = {staged[i]};");
        }

        /// <summary>
        /// An emulated 64-bit shift (<paramref name="shiftFn"/> = i64_shl / u64_shr / i64_shr on an
        /// emu_i64 = vec2&lt;u32&gt; (lo, hi)). When the shift amount is a compile-time constant -
        /// every 64-bit rotate and most shifts in hashing/crypto code - the result is emitted as a
        /// branch-free expression with exactly the library function's result for that amount,
        /// instead of a call whose three runtime branches (== 0, >= 64, >= 32) the driver compiler
        /// must process at EVERY inlined call site (Blake2b.Compress: 96 G mixes x 8 shifts, seconds
        /// of D3D shader compile per inlined copy). Always wrapped in `emu_i64(...)`: the let-hoist
        /// type inference recognizes that constructor. Otherwise returns the plain call.
        /// </summary>
        protected static string ConstantEmulatedShiftOrCall(string shiftFn, string a, Value amount, string amountExpr)
        {
            if (amount.Resolve() is not PrimitiveValue pv)
                return $"{shiftFn}({a}, u32({amountExpr}))";
            // Same value the library sees through u32(...): a negative constant is >= 64.
            ulong c = pv.BasicValueType == BasicValueType.Int64
                ? unchecked((ulong)pv.Int64Value)
                : unchecked((uint)pv.Int32Value);
            if (c == 0)
                return $"emu_i64({a})";
            switch (shiftFn)
            {
                case "i64_shl":
                    if (c >= 64) return "emu_i64(0u, 0u)";
                    if (c >= 32) return $"emu_i64(0u, {a}.x << {c - 32}u)";
                    return $"emu_i64({a}.x << {c}u, ({a}.y << {c}u) | ({a}.x >> {32 - c}u))";
                case "u64_shr":
                    if (c >= 64) return "emu_i64(0u, 0u)";
                    if (c >= 32) return $"emu_i64({a}.y >> {c - 32}u, 0u)";
                    return $"emu_i64(({a}.x >> {c}u) | ({a}.y << {32 - c}u), {a}.y >> {c}u)";
                case "i64_shr":
                    if (c >= 64) return $"emu_i64(bitcast<u32>(bitcast<i32>({a}.y) >> 31u), bitcast<u32>(bitcast<i32>({a}.y) >> 31u))";
                    if (c >= 32) return $"emu_i64(bitcast<u32>(bitcast<i32>({a}.y) >> {c - 32}u), bitcast<u32>(bitcast<i32>({a}.y) >> 31u))";
                    return $"emu_i64(({a}.x >> {c}u) | ({a}.y << {32 - c}u), bitcast<u32>(bitcast<i32>({a}.y) >> {c}u))";
                default:
                    return $"{shiftFn}({a}, u32({amountExpr}))";
            }
        }

        private int _phiCopyTempCounter;

        /// <summary>
        /// Emits the phi copies of ONE control-flow edge as a parallel copy (see
        /// <see cref="PhiParallelCopy"/>): a source that another copy on this edge overwrites is
        /// read into a <c>let</c> temporary first. Every phi-copy site funnels through here.
        /// </summary>
        /// <param name="copies">(phi variable, value variable) pairs.</param>
        /// <param name="guarded">Targets that take the opaque zero (<see cref="LoopEntryGuards"/>).</param>
        protected void EmitPhiCopies(List<(Variable Target, Variable Source)> copies, (HashSet<string> Targets, string Zero)? guarded = null)
        {
            var targets = new string[copies.Count];
            var sources = new string[copies.Count];
            for (int i = 0; i < copies.Count; i++)
            {
                targets[i] = copies[i].Target.Name;
                sources[i] = copies[i].Source.Name;
            }
            var stage = PhiParallelCopy.SourcesToStage(targets, sources);
            var staged = stage == null ? null : new string[copies.Count];
            if (stage != null)
            {
                for (int i = 0; i < copies.Count; i++)
                {
                    if (!stage[i]) continue;
                    staged![i] = $"_phi_copy_{_phiCopyTempCounter++}";
                    AppendLine($"let {staged[i]} = {copies[i].Source};");
                }
            }
            for (int i = 0; i < copies.Count; i++)
            {
                string source = staged?[i] ?? copies[i].Source.ToString();
                if (guarded is { } guard && guard.Targets.Contains(copies[i].Target.Name))
                    source = $"({source} | vec2<u32>({guard.Zero}))";
                AppendLine($"{copies[i].Target} = {source};");
            }
        }

        // Method Calls
        /// <summary>
        /// Base method-call codegen: maps known math names to emulated-f64 helpers or WGSL builtins, detects
        /// fallback warp/group Reduce implementations and emits subgroup operations, and otherwise emits a
        /// type-correct zero. The kernel and helper generators override this.
        /// </summary>
        /// <param name="methodCall">The IR method call.</param>
        public virtual void GenerateCode(MethodCall methodCall)
        {
            var target = Load(methodCall);
            Declare(target);

            string name = methodCall.Target.Name;

            if (Backend.EnableF64Emulation && methodCall.Count > 0 && TypeGenerator[methodCall[0].Type] == "emu_f64")
            {
                var emuArgs = new List<string>(methodCall.Count);
                for (int i = 0; i < methodCall.Count; i++)
                    emuArgs.Add(Load(methodCall[i]).ToString());
                var emuExpr = EmulatedF64MathExpression(name, emuArgs);
                if (emuExpr != null)
                {
                    AppendLine($"{target} = {emuExpr};");
                    return;
                }
            }
            // XMath.RoundAwayFromZero: WGSL round() is ties-to-even (right for Round/RoundToEven,
            // which the table below maps), so the away-from-zero tie needs its own form. x - trunc(x)
            // is exact, so a genuine .5 tie is detected exactly.
            if (methodCall.Count == 1 && name.Contains("RoundAwayFromZero"))
            {
                var x = Load(methodCall[0]);
                AppendLine($"{target} = select(trunc({x}), trunc({x}) + sign({x}), abs({x} - trunc({x})) >= 0.5);");
                return;
            }
            // XMath.IEEERemainder: x - y * RoundToEven(x / y).
            if (methodCall.Count == 2 && name.Contains("IEEERemainder"))
            {
                var x = Load(methodCall[0]);
                var y = Load(methodCall[1]);
                AppendLine($"{target} = {x} - {y} * round({x} / {y});");
                return;
            }

            // Map common intrinsics if they appear as method calls
            string? wgslFunc = name switch
            {
                // Specialized Intrinsics (Check these first to avoid sub-string matches)
                var n when n.Contains("Rsqrt") => "rsqrt_custom",
                var n when n.Contains("Rcp") => "rcp_custom", // Special handling
                var n when n.Contains("Asin") => "asin",
                var n when n.Contains("Acos") => "acos",
                var n when n.Contains("Atan2") => "atan2",
                var n when n.Contains("Atan") => "atan",
                var n when n.Contains("Sinh") => "sinh",
                var n when n.Contains("Cosh") => "cosh",
                var n when n.Contains("Tanh") => "tanh",
                var n when n.Contains("Step") && !n.Contains("Smooth") => "step",
                var n when n.Contains("SmoothStep") => "smoothstep",
                var n when n.Contains("FusedMultiplyAdd") => "fma",

                var n when n.Contains("PopCount") => "countOneBits",
                var n when n.Contains("TrailingZeroCount") => "countTrailingZeros",
                var n when n.Contains("LeadingZeroCount") => "countLeadingZeros",
                var n when n.Contains("Reverse") => "reverseBits",

                // Standard Math
                var n when n.Contains("Sin") => "sin",
                var n when n.Contains("Cos") => "cos",
                var n when n.Contains("Tan") => "tan",
                var n when n.Contains("Sqrt") => "sqrt",
                var n when n.Contains("Abs") => "abs",
                var n when n.Contains("Pow") => "pow",
                var n when n.Contains("Exp") => "exp",
                var n when n.Contains("Log") => "log",
                var n when n.Contains("Floor") => "floor",
                var n when n.Contains("Ceiling") => "ceil",
                var n when n.Contains("Min") => "min",
                var n when n.Contains("Max") => "max",
                var n when n.Contains("Clamp") => "clamp",
                var n when n.Contains("Sign") => "sign",
                var n when n.Contains("Round") => "round",
                var n when n.Contains("Truncate") => "trunc",
                var n when n.Contains("Lerp") || n.Contains("Mix") => "mix",
                var n when n.Contains("Select") => "select_custom",

                var n when n.Contains("Sinh") => "sinh",
                var n when n.Contains("Cosh") => "cosh",
                var n when n.Contains("Tanh") => "tanh",

                _ => null
            };

            if (wgslFunc != null)
            {
                if (methodCall.Count == 1)
                {
                    var arg = Load(methodCall[0]);

                    if (wgslFunc == "rcp_custom")
                    {
                        AppendLine($"{target} = 1.0 / {arg};");
                        return;
                    }
                    if (wgslFunc == "rsqrt_custom")
                    {
                        AppendLine($"{target} = 1.0 / sqrt({arg});");
                        return;
                    }
                    // MathF.Sqrt / Math.Sqrt reached as a call: correctly rounded on f32, as the SqrtF value
                    if (wgslFunc == "sqrt" && CorrectlyRoundedF32 && TypeGenerator[methodCall[0].Type] == "f32")
                    {
                        AppendLine($"{target} = _f32_sqrt_rn({arg});");
                        return;
                    }

                    string call = $"{wgslFunc}({arg})";
                    if (wgslFunc == "sign" && (TypeGenerator[methodCall.Type] == "i32" || TypeGenerator[methodCall.Type] == "u32"))
                    {
                        call = $"i32({call})";
                    }
                    AppendLine($"{target} = {call};");
                    return;
                }
                else if (methodCall.Count == 2)
                {
                    var arg1 = Load(methodCall[0]);
                    var arg2 = Load(methodCall[1]);
                    AppendLine($"{target} = {wgslFunc}({arg1}, {arg2});");
                    return;
                }
                else if (methodCall.Count == 3)
                {
                    var arg1 = Load(methodCall[0]);
                    var arg2 = Load(methodCall[1]);
                    var arg3 = Load(methodCall[2]);

                    // Select(cond, trueVal, falseVal) -> select(falseVal, trueVal, cond)
                    if (wgslFunc == "select_custom")
                    {
                        AppendLine($"{target} = select({arg3}, {arg2}, {arg1});");
                    }
                    else
                    {
                        // FMA or Mix usually
                        AppendLine($"{target} = {wgslFunc}({arg1}, {arg2}, {arg3});");
                    }
                    return;
                }
                else if (methodCall.Count == 3)
                {
                    var arg1 = Load(methodCall[0]);
                    var arg2 = Load(methodCall[1]);
                    var arg3 = Load(methodCall[2]);
                    AppendLine($"{target} = {wgslFunc}({arg1}, {arg2}, {arg3});");
                    return;
                }
            }


            // --- Smart Fallback: Reduction Method Detection ---
            // When GroupExtensions.Reduce / WarpExtensions.Reduce is not registered as an
            // intrinsic for the current backend, ILGPU falls back to the IL implementation
            // (PTXWarpExtensions.Reduce, ILWarpExtensions.Reduce, etc.). The resulting IR
            // MethodCall has a source MethodInfo for the specialized generic variant (e.g.
            // Reduce<int, MaxInt32>). We detect this pattern and emit the appropriate WGSL
            // subgroup intrinsic based on TReduction.CLCommand.
            //
            // CRITICAL: ILGroupExtensions.AllReduce compiles Warp.IsFirstLane as Group.IsFirstThread
            // (i.e. local_id.x==0 && local_id.y==0 && local_id.z==0), which is only TRUE for thread 0
            // of the workgroup. This means only subgroup 0's result ever reaches shared memory.
            // FIX: After the warp-level subgroup op, we emit a complete cross-subgroup barrier
            // accumulation using _grp_sg_results[]. ALL threads then hold the workgroup-wide result,
            // so the subsequent (broken) thread-0-only atomicMax correctly writes the final value.
            var sourceMethodInfo = methodCall.Target.Source as MethodInfo;
            if (sourceMethodInfo != null &&
                (sourceMethodInfo.Name == "Reduce" || sourceMethodInfo.Name == "AllReduce") &&
                sourceMethodInfo.IsGenericMethod)
            {
                string? subgroupOp = GetSubgroupReduceOp(sourceMethodInfo);
                // Early-compute wgslType to check if 64-bit emulated
                string earlyIrType = TypeGenerator[methodCall.Type];
                string earlyWgslType = GetReductionWgslType(sourceMethodInfo) ?? earlyIrType;
                bool is64BitReduce = earlyWgslType.StartsWith("emu_");

                // CRITICAL: subgroupMax/Min/Add do NOT work on vec2<u32> (emulated 64-bit types).
                // Force 64-bit types to the no-subgroups shared-memory path.
                if (subgroupOp != null && HasSubgroups && !is64BitReduce)
                {
                    AppendLine($"// Reduce fallback (group-level): {methodCall.Target.Name} -> {subgroupOp}");
                    var reduceSrc = methodCall.Count > 0 ? Load(methodCall[0]) : null;
                    if (reduceSrc != null)
                    {
                        // Signal kernel generator to declare _grp_sg_results workgroup array
                        UsesGroupReduce = true;

                        // Determine effective WGSL type from TReduction (handles u32, f32, emu_* correctly)
                        string irType = earlyIrType;
                        string wgslType = earlyWgslType;
                        bool needsBitcast = wgslType != irType;

                        // Determine scalar accumulation op from subgroupOp name
                        string wgslAccumOp;
                        if (subgroupOp.EndsWith("Max", StringComparison.Ordinal))
                            wgslAccumOp = "max";
                        else if (subgroupOp.EndsWith("Min", StringComparison.Ordinal))
                            wgslAccumOp = "min";
                        else
                            wgslAccumOp = "+";

                        // Step 1: intra-subgroup reduce (with correct type for subgroup op)
                        string warpResult = $"_warp_sg_result_{target.Name}";
                        string srcExpr = needsBitcast ? $"bitcast<{wgslType}>({reduceSrc})" : $"{reduceSrc}";
                        AppendLine($"var {warpResult} : {wgslType} = {subgroupOp}({srcExpr});");

                        // Step 2: first lane of each subgroup stores to _grp_sg_results
                        AppendLine($"if (subgroup_invocation_id == 0u) {{");
                        PushIndent();
                        AppendLine($"_grp_sg_results[subgroup_id] = {BitcastToU32(warpResult, wgslType)};");
                        PopIndent();
                        AppendLine("}");

                        // Step 3: workgroup barrier so all subgroups have written
                        AppendLine("workgroupBarrier();");

                        // Step 4: all threads cooperatively reduce across subgroups
                        string load0Expr = BitcastFromU32("_grp_sg_results[0u]", wgslType);
                        string loadNExpr = BitcastFromU32("_grp_sg_results[_sgi]", wgslType);
                        AppendLine("{");
                        PushIndent();
                        AppendLine($"var _grp_accum : {wgslType} = {load0Expr};");
                        AppendLine("let _num_sgs : u32 = workgroup_size.x / subgroup_size;");
                        AppendLine("for (var _sgi : u32 = 1u; _sgi < _num_sgs; _sgi++) {");
                        PushIndent();
                        string elemExpr = loadNExpr;
                        if (wgslAccumOp == "+")
                            AppendLine($"_grp_accum = _grp_accum + {elemExpr};");
                        else
                            AppendLine($"_grp_accum = {wgslAccumOp}(_grp_accum, {elemExpr});");
                        PopIndent();
                        AppendLine("}");
                        // Write back, bitcasting to IR type if needed
                        if (needsBitcast)
                            AppendLine($"{target} = bitcast<{irType}>(_grp_accum);");
                        else
                            AppendLine($"{target} = _grp_accum;");
                        PopIndent();
                        AppendLine("}");
                        return;
                    }
                }
                else if (subgroupOp != null || (subgroupOp != null && is64BitReduce))
                {
                    // No subgroups (or 64-bit emulated type): workgroup-level shared-memory reduction.
                    var reduceSrc = methodCall.Count > 0 ? Load(methodCall[0]) : null;
                    if (reduceSrc != null)
                    {
                        UsesWarpShuffleEmulation = true;

                        // Determine effective WGSL type from TReduction
                        string irType = earlyIrType;
                        string wgslType = earlyWgslType;
                        bool needsBitcast = wgslType != irType;

                        string wgslAccumOp;
                        if (subgroupOp.EndsWith("Max", StringComparison.Ordinal))
                            wgslAccumOp = "max";
                        else if (subgroupOp.EndsWith("Min", StringComparison.Ordinal))
                            wgslAccumOp = "min";
                        else
                            wgslAccumOp = "+";

                        AppendLine($"// Reduce via shared memory{(is64BitReduce ? " (64-bit emulated)" : " (subgroups unavailable)")}: {methodCall.Target.Name}");

                        bool is64Bit = is64BitReduce;

                        // Step 1: all threads write their value to shared memory
                        string storeVal = needsBitcast ? $"bitcast<{wgslType}>({reduceSrc})" : $"{reduceSrc}";
                        bool isOzakiF64 = wgslType == "emu_f64" && Backend.UseOzakiF64Emulation;
                        if (is64Bit)
                        {
                            if (isOzakiF64)
                            {
                                // Ozaki emu_f64 = vec4<f32>: store all 4 components
                                AppendLine($"_warp_shuffle_buf[local_index * 4u] = bitcast<u32>({storeVal}.x);");
                                AppendLine($"_warp_shuffle_buf[local_index * 4u + 1u] = bitcast<u32>({storeVal}.y);");
                                AppendLine($"_warp_shuffle_buf[local_index * 4u + 2u] = bitcast<u32>({storeVal}.z);");
                                AppendLine($"_warp_shuffle_buf[local_index * 4u + 3u] = bitcast<u32>({storeVal}.w);");
                            }
                            else
                            {
                                // Dekker emu_f64 = vec2<f32> or emu_i64/emu_u64 = vec2<u32>: store 2 components
                                AppendLine($"_warp_shuffle_buf[local_index * 2u] = bitcast<u32>({storeVal}.x);");
                                AppendLine($"_warp_shuffle_buf[local_index * 2u + 1u] = bitcast<u32>({storeVal}.y);");
                            }
                        }
                        else
                        {
                            AppendLine($"_warp_shuffle_buf[local_index] = {BitcastToU32(storeVal, wgslType)};");
                        }
                        AppendLine("workgroupBarrier();");

                        // Step 2: all threads cooperatively reduce across the workgroup
                        string componentType = wgslType == "emu_f64" ? Backend.F64ComponentType : "u32";
                        string load0, loadN;
                        if (is64Bit)
                        {
                            if (isOzakiF64)
                            {
                                // Ozaki: reconstruct vec4<f32> from 4 u32 slots
                                load0 = $"{wgslType}(bitcast<{componentType}>(_warp_shuffle_buf[0u]), bitcast<{componentType}>(_warp_shuffle_buf[1u]), bitcast<{componentType}>(_warp_shuffle_buf[2u]), bitcast<{componentType}>(_warp_shuffle_buf[3u]))";
                                loadN = $"{wgslType}(bitcast<{componentType}>(_warp_shuffle_buf[_ri * 4u]), bitcast<{componentType}>(_warp_shuffle_buf[_ri * 4u + 1u]), bitcast<{componentType}>(_warp_shuffle_buf[_ri * 4u + 2u]), bitcast<{componentType}>(_warp_shuffle_buf[_ri * 4u + 3u]))";
                            }
                            else
                            {
                                // Dekker or integer: reconstruct from 2 u32 slots
                                load0 = $"{wgslType}(bitcast<{componentType}>(_warp_shuffle_buf[0u]), bitcast<{componentType}>(_warp_shuffle_buf[1u]))";
                                loadN = $"{wgslType}(bitcast<{componentType}>(_warp_shuffle_buf[_ri * 2u]), bitcast<{componentType}>(_warp_shuffle_buf[_ri * 2u + 1u]))";
                            }
                        }
                        else
                        {
                            load0 = BitcastFromU32("_warp_shuffle_buf[0u]", wgslType);
                            loadN = BitcastFromU32("_warp_shuffle_buf[_ri]", wgslType);
                        }
                        AppendLine("{");
                        PushIndent();
                        AppendLine($"var _reduce_accum : {wgslType} = {load0};");
                        AppendLine("for (var _ri : u32 = 1u; _ri < workgroup_size.x; _ri++) {");
                        PushIndent();
                        // For 64-bit emulated types, use emulated math helpers instead of
                        // WGSL built-ins (max/min do component-wise on vec2, + lacks carry propagation)
                        string accumExpr = GetEmulated64BitAccumExpr(is64Bit, wgslType, wgslAccumOp, "_reduce_accum", loadN);
                        AppendLine($"_reduce_accum = {accumExpr};");
                        PopIndent();
                        AppendLine("}");
                        if (needsBitcast)
                            AppendLine($"{target} = bitcast<{irType}>(_reduce_accum);");
                        else
                            AppendLine($"{target} = _reduce_accum;");
                        PopIndent();
                        AppendLine("}");
                        AppendLine("workgroupBarrier();");
                        return;
                    }
                }
            }


            // Nothing implements the call. This used to emit a zero ("// Call: X (Unmapped)") and run: the unremapped
            // MathF.Cbrt came out 0 on WebGPU instead of failing to compile like on every other backend (Data
            // 2026-11-18). No suite kernel reached it (kernel-dump --all-browser, 829 kernels). Fail loudly.
            // Test: Kernel_CallingAMethodWithoutBody_FailsLoudly.
            throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                feature: $"call to '{methodCall.Target.Name}'",
                backend: global::ILGPU.Runtime.AcceleratorType.WebGPU,
                remediation: "The method has no IL body and no intrinsic or remapping implements it, so no device can run it. Use a method with "
                        + "a body, or report the missing intrinsic / remap (System.Math / MathF members are remapped: see "
                        + "RemappedIntrinsics). Velocity, Wasm, CUDA and OpenCL refuse such a kernel too.");
        }


        // Casts
        /// <summary>Emits a plain copy of the integer as the pointer value.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(IntAsPointerCast value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {source}; // intAsPtr");
        }

        /// <summary>Emits a constructor cast of the pointer value to the target integer type.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(PointerAsIntCast value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {target.Type}({source}); // ptrAsInt");
        }

        /// <summary>Base implementation emits a plain copy.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(PointerCast value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {source}; // ptrCast");
        }

        /// <summary>Emits a copy; a pointer-typed result is bound with <c>let</c> since WGSL pointers cannot be <c>var</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(AddressSpaceCast value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            if (target.Type.StartsWith("ptr<"))
            {
                // WGSL pointers cannot be declared with `var` (Declare() skips ptr types
                // for that reason). Emit a combined declare + initialize via `let` so
                // the variable is defined and bound in one statement. Track the name
                // in declaredVariables so subsequent Load() / Declare() don't re-emit.
                if (declaredVariables.Add(target.Name))
                    AppendLine($"let {target} = {source}; // addrSpaceCast");
                return;
            }
            Declare(target);
            AppendLine($"{target} = {source}; // addrSpaceCast");
        }

        /// <summary>
        /// Emits a bit reinterpretation from float to integer: <c>bitcast</c>, or the emulation encoder (f64 to
        /// IEEE bits, emulated f16, bf16, FP8, FP4) so emulated types yield their real bit pattern.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(FloatAsIntCast value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            Declare(target);
            // IR-level Float16 source on emulated path: WGSL type is "f32" (Half value
            // promoted to f32 for compute), but the f32 BIT PATTERN is NOT the Half BIT
            // PATTERN. AscendingHalf / DescendingHalf radix-sort encodings depend on
            // operating on the 16-bit Half bits (NumBits=16, sign at bit 15). A naive
            // bitcast<i32>(f32_holding_half_value) gives the f32 IEEE-754 bits instead,
            // which makes radix sort silently produce wrong output (every Half value in
            // the test range f32-encodes to the same low 16 bits = 0x0000 since the
            // mantissa lives in f32 bits 0..22). Round-trip through _f32_to_f16 to recover
            // the Half raw 16-bit pattern in the low 16 bits of a u32, then cast to i32.
            // Native f16 path (source.Type == "f16") keeps its existing packed-vec2 emit.
            bool isEmulatedHalfSource =
                value.Value.Type is global::ILGPU.IR.Types.PrimitiveType pt &&
                pt.BasicValueType == global::ILGPU.BasicValueType.Float16 &&
                source.Type == "f32";
            if (source.Type == "f16")
            {
                // f16 is 2 bytes, target is i32 (4 bytes) -- size-mismatched bitcast is invalid in WGSL.
                // Pack f16 into the low 16 bits of a u32 via vec2<f16>, then cast to i32.
                AppendLine($"{target} = i32(bitcast<u32>(vec2<f16>({source}, f16(0.0))));");
            }
            else if (isEmulatedHalfSource)
            {
                _kernelReferencesF16Helpers = true;
                AppendLine($"{target} = i32(_f32_to_f16({source}));");
            }
            else if (value.Value.Type is global::ILGPU.IR.Types.PrimitiveType bpt &&
                bpt.BasicValueType == global::ILGPU.BasicValueType.BFloat16)
            {
                // bf16 is always emulated (WGSL "f32"); FloatAsInt(bf16) must yield the 16-bit
                // bf16 pattern (AscendingBFloat16 radix sort, NumBits=16) - recover it via
                // _f32_to_bf16, not a bitcast of the promoted f32.
                _kernelReferencesBF16Helpers = true;
                AppendLine($"{target} = i32(_f32_to_bf16({source}));");
            }
            else if (value.Value.Type is global::ILGPU.IR.Types.PrimitiveType fpt &&
                (fpt.BasicValueType == global::ILGPU.BasicValueType.Float8E4M3 ||
                 fpt.BasicValueType == global::ILGPU.BasicValueType.Float8E5M2))
            {
                // FP8 is always emulated (WGSL "f32"); FloatAsInt(fp8) must yield the 8-bit FP8
                // pattern (AscendingFloat8E4M3/E5M2 radix sort, NumBits=8) - recover it via
                // _f32_to_e4m3/_f32_to_e5m2, not a bitcast of the promoted f32.
                _kernelReferencesFP8Helpers = true;
                var fn = fpt.BasicValueType == global::ILGPU.BasicValueType.Float8E4M3
                    ? "_f32_to_e4m3" : "_f32_to_e5m2";
                AppendLine($"{target} = i32({fn}({source}));");
            }
            else if (value.Value.Type is global::ILGPU.IR.Types.PrimitiveType f4pt &&
                f4pt.BasicValueType == global::ILGPU.BasicValueType.Float4E2M1)
            {
                // FP4 is always emulated (WGSL "f32"); FloatAsInt(fp4) must yield the 4-bit E2M1
                // pattern in the low nibble (AscendingFloat4E2M1 radix sort) - recover it via
                // _f32_to_e2m1, not a bitcast of the promoted f32.
                _kernelReferencesFP4Helpers = true;
                AppendLine($"{target} = i32(_f32_to_e2m1({source}));");
            }
            else if (source.Type == "emu_f64")
            {
                // emu_f64 is a Dekker vec2<f32> pair — not the raw IEEE-754 double bits.
                // f64_to_ieee754_bits reconstructs the original 64-bit bit pattern as vec2<u32>,
                // which matches the emu_i64/emu_u64 layout RadixSort bit-extraction requires.
                AppendLine($"{target} = f64_to_ieee754_bits({source});");
            }
            else
            {
                AppendLine($"{target} = bitcast<{target.Type}>({source});");
            }
        }

        /// <summary>
        /// Emits a bit reinterpretation from integer to float: <c>bitcast</c>, or the emulation decoder (f64 from
        /// IEEE bits, emulated f16, bf16, FP8, FP4) for emulated float types.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(IntAsFloatCast value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            Declare(target);
            // Symmetric inverse of FloatAsIntCast for emulated Half: IR-level Float16
            // target on emulated path is WGSL "f32", and the i32 source carries Half raw
            // bits in the low 16 bits. Decode via _f16_to_f32 to recover the value.
            bool isEmulatedHalfTarget =
                value.Type is global::ILGPU.IR.Types.PrimitiveType pt &&
                pt.BasicValueType == global::ILGPU.BasicValueType.Float16 &&
                target.Type == "f32";
            if (target.Type == "f16")
            {
                // i32 is 4 bytes, target f16 is 2 bytes -- size-mismatched bitcast is invalid in WGSL.
                // Reinterpret u32 as vec2<f16> and extract the low half.
                AppendLine($"{target} = bitcast<vec2<f16>>(u32({source})).x;");
            }
            else if (isEmulatedHalfTarget)
            {
                _kernelReferencesF16Helpers = true;
                AppendLine($"{target} = _f16_to_f32(u32({source}) & 0xFFFFu);");
            }
            else if (value.Type is global::ILGPU.IR.Types.PrimitiveType bpt &&
                bpt.BasicValueType == global::ILGPU.BasicValueType.BFloat16)
            {
                // Symmetric inverse for bf16 (always emulated): widen the low-16 bf16 pattern
                // to f32. Defensive - no IntAsFloat->BFloat16 frontend overload today.
                _kernelReferencesBF16Helpers = true;
                AppendLine($"{target} = _bf16_to_f32(u32({source}) & 0xFFFFu);");
            }
            else if (value.Type is global::ILGPU.IR.Types.PrimitiveType fpt &&
                (fpt.BasicValueType == global::ILGPU.BasicValueType.Float8E4M3 ||
                 fpt.BasicValueType == global::ILGPU.BasicValueType.Float8E5M2))
            {
                // Symmetric inverse for FP8 (always emulated): widen the low-8 FP8 pattern to
                // f32. Defensive - no IntAsFloat->Float8 frontend overload today.
                _kernelReferencesFP8Helpers = true;
                var fn = fpt.BasicValueType == global::ILGPU.BasicValueType.Float8E4M3
                    ? "_e4m3_to_f32" : "_e5m2_to_f32";
                AppendLine($"{target} = {fn}(u32({source}) & 0xFFu);");
            }
            else if (value.Type is global::ILGPU.IR.Types.PrimitiveType f4pt &&
                f4pt.BasicValueType == global::ILGPU.BasicValueType.Float4E2M1)
            {
                // Symmetric inverse for FP4 (always emulated): widen the low-nibble E2M1 pattern
                // to f32. Defensive - no IntAsFloat->Float4E2M1 frontend overload today.
                _kernelReferencesFP4Helpers = true;
                AppendLine($"{target} = _e2m1_to_f32(u32({source}) & 0x0Fu);");
            }
            else if (target.Type == "emu_f64")
            {
                // Reconstruct emu_f64 (Dekker vec2<f32>) from the IEEE-754 64-bit bit pattern
                // stored as vec2<u32> (emu_i64 / emu_u64 layout).
                AppendLine($"{target} = f64_from_ieee754_bits({source}.x, {source}.y);");
            }
            else
            {
                AppendLine($"{target} = bitcast<{target.Type}>({source});");
            }
        }

        /// <summary>
        /// Produces a WGSL expression that packs a scalar value into a u32 via bitcast.
        /// For f16 (2 bytes), a direct <c>bitcast&lt;u32&gt;(f16)</c> is invalid because WGSL
        /// requires bitcast operands to have matching byte sizes.  Instead we pack via
        /// <c>bitcast&lt;u32&gt;(vec2&lt;f16&gt;(val, f16(0.0)))</c>.
        /// </summary>
        protected static string BitcastToU32(string expr, string sourceWgslType)
        {
            // WGSL has no bitcast for bool (not a numeric type): 1u / 0u, matching what the host packs.
            if (sourceWgslType == "bool")
                return $"select(0u, 1u, {expr})";
            if (sourceWgslType == "f16")
                return $"bitcast<u32>(vec2<f16>({expr}, f16(0.0)))";
            return $"bitcast<u32>({expr})";
        }

        /// <summary>
        /// Produces a WGSL expression that unpacks a u32 into the given scalar type via bitcast.
        /// For f16 (2 bytes), a direct <c>bitcast&lt;f16&gt;(u32)</c> is invalid.  Instead we
        /// unpack via <c>bitcast&lt;vec2&lt;f16&gt;&gt;(u32).x</c>.
        /// </summary>
        protected static string BitcastFromU32(string expr, string targetWgslType)
        {
            // WGSL has no bitcast to bool: `bitcast<bool>(u32)` fails shader validation, so every kernel with a bool
            // scalar parameter failed on WebGPU (found 2026-10-01 by ScalarPacking_AllKinds_VerifiedAgainstLegacy).
            // The host packs a bool as 1u / 0u, so any non-zero word is true.
            if (targetWgslType == "bool")
                return $"({expr} != 0u)";
            if (targetWgslType == "f16")
                return $"bitcast<vec2<f16>>({expr}).x";
            return $"bitcast<{targetWgslType}>({expr})";
        }

        // Atomics & Barriers

        /// <summary>
        /// Override in subclasses to indicate whether the atomic target pointer refers to a
        /// float-typed parameter. WGSL has no atomic&lt;f32&gt;, so float atomics are stored as
        /// atomic&lt;u32&gt; (raw bits) and emulated via a CAS loop.
        /// </summary>
        protected virtual bool IsFloatAtomicTarget(Value target) => false;

        /// <summary>
        /// Returns true if the atomic target pointer resolves to an unsigned-typed parameter.
        /// WGSL's atomicMin/atomicMax on i32 do signed comparisons, so unsigned reductions need
        /// atomic&lt;u32&gt; buffers and bitcast values to u32 for correct unsigned semantics.
        /// </summary>
        protected virtual bool IsUnsignedAtomicTarget(Value target) => false;

        /// <summary>
        /// Returns true if the atomic target pointer resolves to a buffer with emulated 64-bit
        /// element type (emu_i64, emu_u64, emu_f64). WGSL doesn't support atomic operations on
        /// vec2&lt;u32&gt;, so these use plain storage and direct stores.
        /// </summary>
        protected virtual bool IsEmulated64BitAtomicTarget(Value target) => false;

        /// <summary>
        /// Base atomic codegen: native WGSL atomics for 32-bit values; for emulated 64-bit integers, two 32-bit
        /// atomics for And/Or/Xor and emulation-helper sequences for the other kinds. The kernel generator
        /// overrides this.
        /// </summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="NotSupportedException">An arithmetic atomic on an emulated f64, or an unsupported atomic kind.</exception>
        public virtual void GenerateCode(GenericAtomic value)
        {
            var target = Load(value);
            var ptr = Load(value.Target);
            var val = Load(value.Value);
            Declare(target);

            // WGSL only supports atomicAdd/Min/Max/etc. on i32 and u32.
            // Emulated 64-bit types (emu_i64, emu_u64, emu_f64 = vec2<u32>) cannot use WGSL atomics.
            // The reduction algorithm already accumulates via shared memory; only thread 0 writes
            // the final result, so a plain store is safe (no race condition).
            //
            // Detection: check both the explicit body-struct tracking AND the value's IR type.
            // The IR value type for emulated 64-bit is vec2<u32> (BasicValueType.None for struct types),
            // but we can also check via TypeGenerator which maps to emu_i64/emu_u64/emu_f64.
            string valWgslType = TypeGenerator[value.Value.Type];
            bool isEmu64 = IsEmulated64BitAtomicTarget(value.Target)
                || valWgslType == "emu_i64" || valWgslType == "emu_u64" || valWgslType == "emu_f64";
            if (isEmu64)
            {
                // For emulated 64-bit: read-compare-write using emulation functions.
                // Only thread 0 writes, so no race, but we still emit a compare-and-store
                // pattern since the output buffer may have the identity value.
                string prefix = valWgslType switch
                {
                    "emu_f64" => "f64",
                    "emu_u64" => "u64",
                    // NOTE: TypeGenerator returns "emu_i64" for BOTH long AND ulong, because ILGPU's
                    // BasicValueType enum has no UInt64 member. Must also check value.IsUnsigned.
                    "emu_i64" => value.IsUnsigned ? "u64" : "i64",
                    _ => value.IsUnsigned ? "u64" : "i64"
                };

                string emuOp = value.Kind switch
                {
                    AtomicKind.Max => $"{prefix}_max",
                    AtomicKind.Min => $"{prefix}_min",
                    AtomicKind.Add => $"{prefix}_add",
                    AtomicKind.Exchange => null,  // plain store
                    _ => $"{prefix}_add"
                };
                if (emuOp != null)
                {
                    // Read current value, apply op, write back
                    string oldVar = $"_emu64_old_{target.Name}";
                    if (valWgslType == "emu_f64")
                    {
                        // emu_f64 (Dekker/Ozaki) atomics: f64 is stored as two u32 words
                        // (IEEE-754 bits). Like i64, we can't atomically update both words.
                        // No lock-free solution exists for f64 arithmetic atomics on WebGPU.
                        throw new NotSupportedException(
                            $"Atomic.{value.Kind} on Float64 is not supported on the WebGPU backend. " +
                            $"Float64 is emulated as two 32-bit words; atomic arithmetic requires both " +
                            $"words to update atomically, which WGSL does not provide. " +
                            $"Use Float32 atomics or restructure to avoid Float64 atomics.");
                    }
                    else
                    {
                        // Check if this is a bitwise op - can use independent i32 atomics
                        bool isBitwiseOp = value.Kind == AtomicKind.And
                            || value.Kind == AtomicKind.Or
                            || value.Kind == AtomicKind.Xor;

                        if (isBitwiseOp)
                        {
                            // Bitwise atomics on emulated i64: two independent i32 atomics
                            string atomicOp = value.Kind switch
                            {
                                AtomicKind.And => "atomicAnd",
                                AtomicKind.Or => "atomicOr",
                                AtomicKind.Xor => "atomicXor",
                                _ => "atomicAnd"
                            };
                            // ptr points to vec2<u32> backed by atomic<u32> storage
                            // Access individual components via pointer arithmetic
                            string oldLoVar = $"_emu64_old_lo_{target.Name}";
                            string oldHiVar = $"_emu64_old_hi_{target.Name}";
                            AppendLine($"// i64 bitwise atomic: independent i32 atomics on lo/hi halves");
                            AppendLine($"let {oldLoVar} = {atomicOp}(&(*{ptr}).x, {val}.x);");
                            AppendLine($"let {oldHiVar} = {atomicOp}(&(*{ptr}).y, {val}.y);");
                            AppendLine($"{target} = {valWgslType}({oldLoVar}, {oldHiVar});");
                        }
                        else if (value.Kind == AtomicKind.Add)
                        {
                            // i64 atomicAdd: lock-free CAS loop on lo half + atomicAdd on hi half.
                            // CAS on lo serializes lo-half updates. atomicAdd on hi is commutative,
                            // so concurrent carries from multiple threads produce the correct result
                            // regardless of ordering. No lock buffer needed.
                            string oldLoVar = $"_emu64_old_lo_{target.Name}";
                            string newLoVar = $"_emu64_new_lo_{target.Name}";
                            string carryVar = $"_emu64_carry_{target.Name}";
                            string casResVar = $"_emu64_cas_{target.Name}";
                            AppendLine($"// i64 atomicAdd: CAS-lo + atomicAdd-hi (lock-free)");
                            AppendLine($"var {oldLoVar} = atomicLoad(&(*{ptr}).x);");
                            AppendLine($"loop {{");
                            PushIndent();
                            AppendLine($"let {newLoVar} = {oldLoVar} + {val}.x;");
                            AppendLine($"let {carryVar} = select(0u, 1u, {newLoVar} < {oldLoVar});");
                            AppendLine($"let {casResVar} = atomicCompareExchangeWeak(&(*{ptr}).x, {oldLoVar}, {newLoVar});");
                            AppendLine($"if ({casResVar}.exchanged) {{");
                            PushIndent();
                            AppendLine($"let _old_hi_{target.Name} = atomicAdd(&(*{ptr}).y, {val}.y + {carryVar});");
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
                            // i64 Min/Max: not safely implementable with only i32 atomics
                            // without a spinlock. Both halves must be read and compared as a
                            // single 64-bit value, which requires atomic consistency across
                            // two separate u32 words. Throw rather than silently produce
                            // wrong results.
                            throw new NotSupportedException(
                                $"Atomic.{value.Kind} on Int64/UInt64 is not supported on the WebGPU backend. " +
                                $"WebGPU only has 32-bit atomics; i64 {value.Kind} requires 64-bit compare-and-swap " +
                                $"which WGSL does not provide. Use i32 atomics or restructure to avoid i64 {value.Kind}.");
                        }
                    }
                }

                else
                {
                    // i64 Exchange: not safely implementable with only i32 atomics.
                    // Both halves must update atomically or a reader sees torn state.
                    // Plain store was here before - silently produced wrong results.
                    throw new NotSupportedException(
                        $"Atomic.Exchange on Int64/UInt64 is not supported on the WebGPU backend. " +
                        $"WebGPU only has 32-bit atomics; i64 Exchange requires both halves to update " +
                        $"atomically, which WGSL does not provide. Use i32 atomics or restructure.");
                }
                return;
            }

            // Float atomics (f32/f16) must be emulated using a CAS loop on atomic<u32>.
            if (IsFloatAtomicTarget(value.Target))
            {
                // The buffer is declared as atomic<u32>. We bitcast f32 <-> u32.
                // CAS loop: atomically read-modify-write the float value.
                string casOld = $"_cas_old_{target.Name}";
                string casNew = $"_cas_new_{target.Name}";
                string casRes = $"_cas_res_{target.Name}";

                string floatType = target.Type;
                AppendLine($"var {casOld} = atomicLoad({ptr});");
                AppendLine($"loop {{");
                PushIndent();

                string floatOld = BitcastFromU32(casOld, floatType);
                string newFloat = value.Kind switch
                {
                    AtomicKind.Add => $"{floatOld} + {val}",
                    AtomicKind.Max => $"max({floatOld}, {val})",
                    AtomicKind.Min => $"min({floatOld}, {val})",
                    AtomicKind.Exchange => $"{val}",
                    _ => throw new NotSupportedException($"Unsupported float atomic kind: {value.Kind}")
                };

                AppendLine($"let {casNew} = {BitcastToU32(newFloat, floatType)};");
                AppendLine($"let {casRes} = atomicCompareExchangeWeak({ptr}, {casOld}, {casNew});");
                AppendLine($"if ({casRes}.exchanged) {{ break; }}");
                AppendLine($"{casOld} = {casRes}.old_value;");
                PopIndent();
                AppendLine($"}}");
                AppendLine($"{target} = {BitcastFromU32(casOld, floatType)};");
            }
            else if (IsUnsignedAtomicTarget(value.Target))
            {
                // Buffer is atomic<u32>. Values from ILGPU IR are i32, need bitcast to u32.
                string op = value.Kind switch
                {
                    AtomicKind.Add => "atomicAdd",
                    AtomicKind.And => "atomicAnd",
                    AtomicKind.Or => "atomicOr",
                    AtomicKind.Xor => "atomicXor",
                    AtomicKind.Max => "atomicMax",
                    AtomicKind.Min => "atomicMin",
                    AtomicKind.Exchange => "atomicExchange",
                    _ => throw new NotSupportedException($"Unsupported unsigned atomic kind: {value.Kind}")
                };

                // Bitcast value to u32 for unsigned atomic semantics
                AppendLine($"{target} = bitcast<i32>({op}({ptr}, bitcast<u32>({val})));");
            }
            else
            {
                string op = value.Kind switch
                {
                    AtomicKind.Add => "atomicAdd",
                    AtomicKind.And => "atomicAnd",
                    AtomicKind.Or => "atomicOr",
                    AtomicKind.Xor => "atomicXor",
                    AtomicKind.Max => "atomicMax",
                    AtomicKind.Min => "atomicMin",
                    AtomicKind.Exchange => "atomicExchange",
                    _ => throw new NotSupportedException($"Unsupported atomic kind: {value.Kind}")
                };

                AppendLine($"{target} = {op}({ptr}, {val});");
            }
        }


        /// <summary>Emits <c>atomicCompareExchangeWeak(...).old_value</c> for 32-bit values.</summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="NotSupportedException">The value is a 64-bit integer (WGSL has no 64-bit CAS).</exception>
        public virtual void GenerateCode(AtomicCAS value)
        {
            var target = Load(value);
            var ptr = Load(value.Target);
            var cmp = Load(value.Value);
            var val = Load(value.CompareValue);

            // i64 CAS: WGSL has no 64-bit atomicCompareExchangeWeak.
            // i64 is emulated as vec2<u32> and WGSL only has 32-bit CAS.
            // Cannot CAS two u32 halves atomically without hardware support.
            var targetType = TypeGenerator[value.Type];
            if (targetType == "emu_i64" || targetType == "emu_u64")
            {
                throw new NotSupportedException(
                    "Atomic.CompareExchange on Int64/UInt64 is not supported on the WebGPU backend. " +
                    "WebGPU only has 32-bit atomicCompareExchangeWeak; i64 CAS requires a 64-bit " +
                    "compare-and-swap which WGSL does not provide.");
            }

            Declare(target);
            AppendLine($"{target} = atomicCompareExchangeWeak({ptr}, {cmp}, {val}).old_value;");
        }



        /// <summary>Emits <c>workgroupBarrier();</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(MemoryBarrier value)
        {
            AppendLine("workgroupBarrier();");
        }

        /// <summary>
        /// <c>Group.BarrierPopCount</c> / <c>BarrierAnd</c> / <c>BarrierOr</c>: a barrier that also combines a predicate
        /// across the workgroup. Barrier (earlier readers are done), invocation 0 resets <c>_pred_barrier_count</c>,
        /// barrier, counted invocations <c>atomicAdd</c> 1 (PopCount / Or count true predicates, And counts false ones),
        /// barrier, invocation 0 copies the total to <c>_pred_barrier_result</c>, and every invocation reads it with
        /// <c>workgroupUniformLoad</c> - so the result is uniform and may control later barriers (the usual
        /// <c>while (Group.BarrierOr(changed))</c> loop). Until 2026-10-13 this emitted only <c>workgroupBarrier();</c>
        /// and the result was never computed.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(PredicateBarrier value)
        {
            var target = Load(value);
            var predicate = Load(value.Predicate);
            Declare(target);
            AppendLine("workgroupBarrier();");
            // Also orders the lanes' STORAGE writes before the barrier, as Group.Barrier() does (workgroupBarrier covers only
            // workgroup memory): plain storage stores (int views, [ExclusiveWordWrites] byte views) made before a
            // Group.BarrierOr / And / PopCount must be visible to the group's other lanes after it (Geordi, 2026-12-07).
            AppendLine("storageBarrier();");
            AppendLine("if (local_index == 0u) { atomicStore(&_pred_barrier_count, 0u); }");
            AppendLine("workgroupBarrier();");
            AppendLine(value.Kind == PredicateBarrierKind.And
                ? $"if (!({predicate})) {{ atomicAdd(&_pred_barrier_count, 1u); }}"
                : $"if ({predicate}) {{ atomicAdd(&_pred_barrier_count, 1u); }}");
            AppendLine("workgroupBarrier();");
            AppendLine("if (local_index == 0u) { _pred_barrier_result = atomicLoad(&_pred_barrier_count); }");
            var total = $"workgroupUniformLoad(&_pred_barrier_result)";
            AppendLine(value.Kind switch
            {
                PredicateBarrierKind.PopCount => $"{target} = i32({total});",
                PredicateBarrierKind.And => $"{target} = {total} == 0u;",
                _ => $"{target} = {total} != 0u;",
            });
        }

        // Warp Operations
        /// <summary>
        /// Emits a broadcast. Group-level: the origin thread writes <c>_broadcast_temp</c> between workgroup
        /// barriers. Warp-level: <c>subgroupBroadcastFirst</c> when subgroups are available, otherwise lane 0's
        /// value read through <c>_warp_shuffle_buf</c>.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(Broadcast value)
        {
            var target = Load(value);
            var source = Load(value.Variable);
            var origin = Load(value.Origin);
            Declare(target);

            if (value.Kind == global::ILGPU.IR.Values.BroadcastKind.GroupLevel)
            {
                // Workgroup-level broadcast: use shared memory + barrier
                // 1. Origin thread writes value to shared memory
                // 2. All threads synchronize
                // 3. All threads read from shared memory
                AppendLine($"if (i32(local_index) == {origin}) {{");
                PushIndent();
                AppendLine($"_broadcast_temp = {source};");
                PopIndent();
                AppendLine("}");
                AppendLine("workgroupBarrier();");
                AppendLine($"{target} = _broadcast_temp;");
                AppendLine("workgroupBarrier();");
            }
            else
            {
                // WarpLevel broadcast — broadcast from lane 0 of the warp
                if (HasSubgroups)
                {
                    AppendLine($"{target} = subgroupBroadcastFirst({source});");
                }
                else
                {
                    // Shared-memory emulation: write all values, read from warp-base (lane 0)
                    var warpBase = $"_warp_base_{target.Name}";
                    AppendLine($"_warp_shuffle_buf[local_index] = {BitcastToU32($"{source}", source.Type)};");
                    AppendLine("workgroupBarrier();");
                    AppendLine($"let {warpBase} = (local_index / workgroup_size.x) * workgroup_size.x;");
                    AppendLine($"{target} = {BitcastFromU32($"_warp_shuffle_buf[{warpBase}]", target.Type)};");
                    AppendLine("workgroupBarrier();");
                }
            }
        }

        /// <summary>
        /// Emits a warp shuffle: <c>subgroupShuffle</c>/<c>Xor</c>/<c>Up</c>/<c>Down</c> per shuffle kind when
        /// subgroups are available, otherwise a shared-memory exchange through <c>_warp_shuffle_buf</c> with
        /// workgroup barriers.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(WarpShuffle value)
        {
            var target = Load(value);
            var source = Load(value.Variable);
            var origin = Load(value.Origin);
            Declare(target);
            if (HasSubgroups)
            {
                // Map the shuffle KIND to the matching WGSL subgroup builtin. Emitting plain
                // subgroupShuffle (absolute source lane) for an Xor/Up/Down shuffle is wrong:
                // ShuffleXor's butterfly reduce reads lane (id ^ mask), not lane (mask). The
                // idiomatic subgroupShuffleXor is also what Tint accepts for the butterfly.
                AppendLine($"{target} = {SubgroupShuffleBuiltin(value.Kind)}({source}, u32({origin}));");
            }
            else
            {
                // Shared-memory emulation: 'origin' is a lane-relative operand (not a global
                // thread index). Compute the source lane WITHIN the warp per shuffle kind:
                //   warp_base = (local_index / warp_size) * warp_size
                //   lane      = local_index - warp_base
                //   src_lane  = Generic: origin | Xor: lane^origin | Up: lane-origin | Down: lane+origin
                var warpBase = $"_wb_{target.Name}";
                var lane = $"_wl_{target.Name}";
                AppendLine($"_warp_shuffle_buf[local_index] = {BitcastToU32($"{source}", source.Type)};");
                AppendLine("workgroupBarrier();");
                AppendLine($"let {warpBase} = (local_index / u32(workgroup_size.x)) * u32(workgroup_size.x);");
                AppendLine($"let {lane} = local_index - {warpBase};");
                var srcLane = EmulatedShuffleSrcLane(value.Kind, lane, $"u32({origin})");
                AppendLine($"{target} = {BitcastFromU32($"_warp_shuffle_buf[{warpBase} + ({srcLane})]", target.Type)};");
                AppendLine("workgroupBarrier();");
            }
        }

        /// <summary>
        /// Returns the WGSL subgroup shuffle builtin for the given shuffle kind.
        /// </summary>
        private static string SubgroupShuffleBuiltin(ShuffleKind kind) => kind switch
        {
            ShuffleKind.Xor => "subgroupShuffleXor",
            ShuffleKind.Up => "subgroupShuffleUp",
            ShuffleKind.Down => "subgroupShuffleDown",
            _ => "subgroupShuffle",
        };

        /// <summary>
        /// Computes the source-lane expression (within the warp) for shared-memory shuffle
        /// emulation, given the lane-within-warp expression and the shuffle operand.
        /// </summary>
        private static string EmulatedShuffleSrcLane(ShuffleKind kind, string lane, string operand) => kind switch
        {
            ShuffleKind.Xor => $"{lane} ^ {operand}",
            ShuffleKind.Up => $"{lane} - {operand}",
            ShuffleKind.Down => $"{lane} + {operand}",
            _ => operand,
        };

        /// <summary>
        /// Emits a sub-warp shuffle: the matching WGSL subgroup builtin when subgroups are available, otherwise
        /// a shared-memory exchange through <c>_warp_shuffle_buf</c> with workgroup barriers.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(SubWarpShuffle value)
        {
            var target = Load(value);
            var source = Load(value.Variable);
            var origin = Load(value.Origin);
            Declare(target);
            if (HasSubgroups)
            {
                AppendLine($"{target} = {SubgroupShuffleBuiltin(value.Kind)}({source}, u32({origin}));");
            }
            else
            {
                // Same fix as WarpShuffle: origin is lane-relative, buffer is global.
                var warpBase = $"_wb_{target.Name}";
                var lane = $"_wl_{target.Name}";
                AppendLine($"_warp_shuffle_buf[local_index] = {BitcastToU32($"{source}", source.Type)};");
                AppendLine("workgroupBarrier();");
                AppendLine($"let {warpBase} = (local_index / u32(workgroup_size.x)) * u32(workgroup_size.x);");
                AppendLine($"let {lane} = local_index - {warpBase};");
                var srcLane = EmulatedShuffleSrcLane(value.Kind, lane, $"u32({origin})");
                AppendLine($"{target} = {BitcastFromU32($"_warp_shuffle_buf[{warpBase} + ({srcLane})]", target.Type)};");
                AppendLine("workgroupBarrier();");
            }
        }

        // Debug/IO
        /// <summary>Debug assertions are dropped; emits nothing.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(DebugAssertOperation value)
        {
            // WGSL doesn't support debug assertions
        }

        /// <summary>Kernel output (printf-style) is not supported; emits nothing.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(WriteToOutput value)
        {
            // WGSL doesn't support stdout
        }

        // Other
        /// <summary>
        /// Emits a select: WGSL <c>select(falseValue, trueValue, cond)</c>. Both operands are values computed before the
        /// select, so a select and an if/else evaluate the same things.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(Predicate value)
        {
            var target = Load(value);
            var cond = Load(value.Condition);
            Declare(target);
            var trueVal = Load(value.TrueValue);
            var falseVal = Load(value.FalseValue);
            AppendLine($"{target} = select({falseVal}, {trueVal}, {cond});");
        }

        /// <summary>Base implementation emits a placeholder 0 for the dynamic shared memory length.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(DynamicMemoryLengthValue value)
        {
            var target = Load(value);
            Declare(target);
            // Use i32 literal (not u32) since the target variable is i32
            AppendLine($"{target} = 0; // dynamic memory length (placeholder)");
        }

        /// <summary>Emits a plain copy of the source; alignment is not applied.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(AlignTo value)
        {
            var target = Load(value);
            var source = Load(value.Source);
            Declare(target);
            AppendLine($"{target} = {source}; // alignTo");
        }

        /// <summary>Binds the result to the source view (AsAligned is a compile-time hint; nothing is emitted).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(AsAligned value)
        {
            // AsAligned is a compile-time alignment hint - the runtime view is unchanged, so
            // alias the result to the source view (same as SubView) and emit nothing. The old
            // Declare(target) + assignment mis-declared the VIEW result with its ELEMENT type
            // (e.g. `var v : struct_403;`) and then indexed it, producing invalid WGSL that
            // naga/Dawn rejects (no production WGSL kernel used AsAligned, so it was latent).
            var source = Load(value.Source);
            Bind(value, source);
        }

        /// <summary>
        /// A view of one element type as another. Supported where the kernel generator lowers it (a shared array viewed
        /// between 32-bit scalars and 16-byte 4-lane structs, WGSLKernelFunctionGenerator); any other is rejected by name
        /// rather than aliased, since indexing the source binding in the target's element units would read wrong data.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.ViewCast value) =>
            throw new NotSupportedException(
                $"WebGPU backend: ArrayView.Cast from {value.SourceElementType} to {value.TargetElementType} " +
                $"({((global::ILGPU.IR.Types.AddressSpaceType)value.Type).AddressSpace} memory) in method '{Method?.Name ?? "unknown"}' " +
                "is not supported. Supported: a shared-memory array viewed between float/int/uint and a 16-byte struct of four of them.");

        /// <summary>
        /// Inline PTX (<c>CudaAsm.Emit</c>) cannot run here: throws <see cref="UnsupportedKernelFeatureException"/>. A block
        /// behind <c>if (CudaAsm.IsSupported)</c> never gets here (BrowserAcceleratorSpecializer folds the condition and the
        /// branch is removed); this one is unguarded. It used to emit nothing: the kernel ran without it, wrong values.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LanguageEmitValue value) =>
            throw UnsupportedKernelFeatureException.InlinePtx(global::ILGPU.Runtime.AcceleratorType.WebGPU, Method?.Name);

        /// <summary>
        /// Emits code for a throw: WGSL has no exceptions, so it writes a comment and leaves the state machine
        /// (<c>current_block = -1</c>) or returns.
        /// </summary>
        /// <param name="value">The throwing IR value.</param>
        public virtual void GenerateThrow(Value value)
        {
            // WebGPU does not support exceptions. 
            // We emit a trap/unreachable, or just a comment if we assume it's unreachable in valid code.
            AppendLine($"// [WGSL] Throw encountered: {value} (Ignored/Unreachable)");

            if (_writesStructuredFlow)
                AppendLine(Method!.ReturnType.IsVoidType ? "return;" : "return _ilgpu_return_val;");
            else if (IsStateMachineActive)
            {
                // Leave the state machine (no later block matches -1).
                AppendLine("current_block = -1;");
                if (!IsForwardStateMachine)
                    AppendLine("break;");
            }
            else
            {
                AppendLine("return;");
            }
        }

        #endregion

        #region Half Conversion Intrinsics

        /// <summary>
        /// Handles <c>HalfExtensions.ConvertHalfToFloat(Half)</c> by emitting a native
        /// WGSL <c>f32(source)</c> conversion instead of the lookup-table implementation
        /// that the CPU path uses. The lookup tables are static .NET arrays that cannot
        /// be accessed from GPU code, so inlining the default implementation produces
        /// all-zero results.
        ///
        /// Emulated path (<c>!HasShaderF16</c>): Half locals are already represented as
        /// <c>f32</c> values in WGSL (see <c>WGSLTypeGenerator</c>), so Half→float is a
        /// pass-through at the IR level. No conversion needed.
        /// </summary>
        public static void GenerateConvertHalfToFloat(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                if (backend.HasShaderF16)
                    codeGenerator.AppendLine($"{target} = f32({operand});");
                else
                    // In emulated mode Half is already f32 - pass through
                    codeGenerator.AppendLine($"{target} = {operand};");
            }
        }

        /// <summary>
        /// Handles <c>HalfExtensions.ConvertFloatToHalf(float)</c> by emitting a native
        /// WGSL <c>f16(source)</c> conversion.
        ///
        /// Emulated path (<c>!HasShaderF16</c>): Half locals are <c>f32</c>, but must carry
        /// Float16 precision. Emits <c>_f16_to_f32(_f32_to_f16(source))</c> to round-trip
        /// through the 16-bit bit pattern, which applies Float16 precision while keeping
        /// the WGSL type <c>f32</c>.
        /// </summary>
        public static void GenerateConvertFloatToHalf(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                if (backend.HasShaderF16)
                    codeGenerator.AppendLine($"{target} = f16({operand});");
                else
                    // In emulated mode Half is f32-typed but needs f16 precision - round-trip
                    codeGenerator.AppendLine($"{target} = _f16_to_f32(_f32_to_f16({operand}));");
            }
        }

        #endregion

        #region Math Intrinsics

        /// <summary>Intrinsic handler for Abs: emits the emulated-f64 helper for emulated doubles, otherwise WGSL <c>abs(x)</c>.</summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateAbs(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Abs")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = abs({operand});");
            }
        }

        /// <summary>
        /// Intrinsic handler for Sign: emits the emulated-f64 helper for emulated doubles, otherwise WGSL
        /// <c>sign(x)</c>, wrapped in <c>i32(...)</c> when the result type is an integer.
        /// </summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateSign(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Sign")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                string call = $"sign({operand})";
                if (codeGenerator.TypeGenerator[value.Type] == "i32" || codeGenerator.TypeGenerator[value.Type] == "u32")
                {
                    call = $"i32({call})";
                }
                codeGenerator.AppendLine($"{target} = {call};");
            }
        }

        /// <summary>
        /// Intrinsic handler for Round: emits the emulated-f64 helper for emulated doubles, otherwise WGSL
        /// <c>round(x)</c> (which rounds halves to even).
        /// </summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateRound(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Round")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = round({operand});");
            }
        }

        /// <summary>Intrinsic handler for Truncate: emits the emulated-f64 helper for emulated doubles, otherwise WGSL <c>trunc(x)</c>.</summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateTruncate(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Truncate")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = trunc({operand});");
            }
        }

        /// <summary>Intrinsic handler for Atan2(y, x): emits the emulated-f64 helper for emulated doubles, otherwise WGSL <c>atan2(y, x)</c>.</summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateAtan2(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Atan2")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var y = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                var x = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = atan2({y}, {x});");
            }
        }

        /// <summary>Intrinsic handler for Max: emits the emulated-f64 helper for emulated doubles, otherwise WGSL <c>max(a, b)</c>.</summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateMax(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Max")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var a = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                var b = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = max({a}, {b});");
            }
        }

        /// <summary>Intrinsic handler for Min: emits the emulated-f64 helper for emulated doubles, otherwise WGSL <c>min(a, b)</c>.</summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateMin(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Min")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var a = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                var b = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = min({a}, {b});");
            }
        }

        /// <summary>
        /// Intrinsic handler for Pow: emits the emulated-f64 helper for emulated doubles, otherwise WGSL
        /// <c>pow(abs(b), e)</c> with the sign restored for a negative base and an odd integer exponent.
        /// </summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GeneratePow(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Pow")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var b = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                var e = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
                codeGenerator.Declare(target);
                // Same negative-base guard as the kernel BinaryArithmetic PowF path.
                codeGenerator.AppendLine($"{target} = pow(abs({b}), {e}) * select(1.0, -1.0, ({b} < 0.0) && ((abs({e}) % 2.0) >= 1.0));");
            }
        }

        /// <summary>Intrinsic handler for Clamp: emits the emulated-f64 helper for emulated doubles, otherwise WGSL <c>clamp(v, min, max)</c>.</summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateClamp(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "Clamp")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var val = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                var min = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
                var max = codeGenerator.LoadIntrinsicValue(methodCall[2].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = clamp({val}, {min}, {max});");
            }
        }

        /// <summary>
        /// <see cref="global::ILGPU.IntrinsicMath.Dot4I8Packed(uint, uint, int)"/>: <c>acc + dot4I8Packed(a, b)</c> when
        /// the WGSL compiler has the <c>packed_4x8_integer_dot_product</c> language feature, otherwise the same sum
        /// with each byte sign-extended by mask and xor. WGSL i32 arithmetic wraps, like dp4a and the managed body.
        /// The IR has no unsigned types, so every operand is bitcast to the type the builtin takes.
        /// </summary>
        /// <summary>
        /// IntrinsicMath.Accurate.Keep: <c>_f32_cwq(x)</c>, an XOR with the opaque zero on a device whose compiler reassociates
        /// (WebGPUBackend.GuardF64ErrorTerms; the slot is requested here), the identity elsewhere.
        /// </summary>
        public static void GenerateKeep(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is not MethodCall methodCall) return;
            var target = codeGenerator.LoadIntrinsicValue(value);
            var x = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
            codeGenerator.Declare(target);
            if (backend.GuardF64ErrorTerms)
            {
                System.Threading.Interlocked.Exchange(ref codeGenerator._baseArgs.OpaqueZero[0], 1);
                codeGenerator.AppendLine($"{target} = _f32_cwq({x});");
            }
            else
                codeGenerator.AppendLine($"{target} = {x};");
        }

        public static void GenerateDot4I8Packed(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is not MethodCall methodCall) return;
            var target = codeGenerator.LoadIntrinsicValue(value);
            var a = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
            var b = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
            var acc = codeGenerator.LoadIntrinsicValue(methodCall[2].Resolve());
            codeGenerator.Declare(target);
            string dot;
            if (backend.HasPackedInt8Dot)
            {
                dot = $"dot4I8Packed(bitcast<u32>({a}), bitcast<u32>({b}))";
            }
            else
            {
                // byte k sign-extended as ((byte ^ 0x80) - 0x80), the same form as IntrinsicMath.Dot4I8PackedSoftware
                string A = $"bitcast<i32>({a})", B = $"bitcast<i32>({b})";
                string S(string x, int shift) => $"(((({x} >> {shift}u) & 0xFF) ^ 0x80) - 0x80)";
                dot = $"({S(A, 0)} * {S(B, 0)} + {S(A, 8)} * {S(B, 8)} + {S(A, 16)} * {S(B, 16)} + {S(A, 24)} * {S(B, 24)})";
            }
            codeGenerator.AppendLine($"{target} = bitcast<{target.Type}>(bitcast<i32>({acc}) + {dot});");
        }

        /// <summary>
        /// <see cref="global::ILGPU.IntrinsicMath.Dot4U8Packed(uint, uint, uint)"/>: <c>acc + dot4U8Packed(a, b)</c> when
        /// the WGSL compiler has the <c>packed_4x8_integer_dot_product</c> language feature, otherwise the same sum
        /// from masked bytes. u32 arithmetic wraps.
        /// </summary>
        public static void GenerateDot4U8Packed(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is not MethodCall methodCall) return;
            var target = codeGenerator.LoadIntrinsicValue(value);
            var a = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
            var b = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
            var acc = codeGenerator.LoadIntrinsicValue(methodCall[2].Resolve());
            codeGenerator.Declare(target);
            string A = $"bitcast<u32>({a})", B = $"bitcast<u32>({b})";
            string dot = backend.HasPackedInt8Dot
                ? $"dot4U8Packed({A}, {B})"
                : $"(({A} & 0xFFu) * ({B} & 0xFFu)"
                    + $" + (({A} >> 8u) & 0xFFu) * (({B} >> 8u) & 0xFFu)"
                    + $" + (({A} >> 16u) & 0xFFu) * (({B} >> 16u) & 0xFFu)"
                    + $" + ({A} >> 24u) * ({B} >> 24u))";
            codeGenerator.AppendLine($"{target} = bitcast<{target.Type}>(bitcast<u32>({acc}) + {dot});");
        }

        /// <summary>Intrinsic handler for FusedMultiplyAdd: emits the emulated-f64 helper for emulated doubles, otherwise WGSL <c>fma(x, y, z)</c>.</summary>
        /// <param name="backend">The WebGPU backend.</param>
        /// <param name="codeGenerator">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateFusedMultiplyAdd(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(codeGenerator, value, "FusedMultiplyAdd")) return;
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var x = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                var y = codeGenerator.LoadIntrinsicValue(methodCall[1].Resolve());
                var z = codeGenerator.LoadIntrinsicValue(methodCall[2].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = fma({x}, {y}, {z});");
            }
        }

        /// <summary>
        /// Generates WGSL code for XMath.Rsqrt (reciprocal square root: 1/sqrt(x)).
        /// </summary>
        public static void GenerateRsqrt(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                // WGSL has inverseSqrt but we use 1.0/sqrt() for clarity
                codeGenerator.AppendLine($"{target} = 1.0 / sqrt({operand});");
            }
        }

        /// <summary>
        /// Generates WGSL code for XMath.Rcp (reciprocal: 1/x).
        /// </summary>
        public static void GenerateRcp(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is MethodCall methodCall)
            {
                var target = codeGenerator.LoadIntrinsicValue(value);
                var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
                codeGenerator.Declare(target);
                codeGenerator.AppendLine($"{target} = 1.0 / {operand};");
            }
        }

        /// <summary>
        /// Generates WGSL code for a warp-level reduction (WarpExtensions.Reduce).
        /// Emits subgroupMax/Min/Add when subgroups are available, otherwise falls back
        /// to a shared-memory butterfly reduction within the warp.
        /// The reduction operation type is determined by TReduction.CLCommand.
        /// </summary>
        public static void GenerateWarpReduce(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (value is not MethodCall methodCall) return;

            var target = codeGenerator.LoadIntrinsicValue(value);
            var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
            codeGenerator.Declare(target);

            var srcMethodInfo = methodCall.Target.Source as MethodInfo;
            string wgslOp = GetSubgroupReduceOp(srcMethodInfo);

            if (backend.HasSubgroups && wgslOp != null)
            {
                codeGenerator.AppendLine($"{target} = {wgslOp}({operand});");
                return;
            }

            // Shared-memory binary-tree warp reduce (subgroups unavailable).
            // Each "warp" is workgroup_size.x threads (consistent with WarpShuffle emulation).
            // Lane 0..workgroup_size.x-1 all contribute; after the loop, lane 0 holds the
            // final result and all lanes read from their warp's slot 0.
            string irType = codeGenerator.TypeGenerator[methodCall.Type];
            string wgslType = codeGenerator.GetReductionWgslType(srcMethodInfo) ?? irType;
            bool needsBitcast = wgslType != irType;
            bool is64Bit = wgslType.StartsWith("emu_");
            bool isOzakiF64 = wgslType == "emu_f64" && backend.UseOzakiF64Emulation;
            string wgslAccumOp = GetWarpReduceAccumOp(wgslOp);
            string sfx = target.Name.Replace("v_", "_").TrimStart('_');

            codeGenerator.UsesWarpShuffleEmulation = true;

            // Step 1: all threads write their value into the shared buffer.
            string storeVal = needsBitcast ? $"bitcast<{wgslType}>({operand})" : $"{operand}";
            if (isOzakiF64)
            {
                codeGenerator.AppendLine($"{{ _warp_shuffle_buf[local_index * 4u] = bitcast<u32>({storeVal}.x); _warp_shuffle_buf[local_index * 4u + 1u] = bitcast<u32>({storeVal}.y); _warp_shuffle_buf[local_index * 4u + 2u] = bitcast<u32>({storeVal}.z); _warp_shuffle_buf[local_index * 4u + 3u] = bitcast<u32>({storeVal}.w); }}");
            }
            else if (is64Bit && wgslType == "emu_f64")
            {
                codeGenerator.AppendLine($"{{ let _wbits_{sfx} = f64_to_ieee754_bits({storeVal}); _warp_shuffle_buf[local_index * 2u] = _wbits_{sfx}.x; _warp_shuffle_buf[local_index * 2u + 1u] = _wbits_{sfx}.y; }}");
            }
            else if (is64Bit)
            {
                codeGenerator.AppendLine($"_warp_shuffle_buf[local_index * 2u] = {storeVal}.x;");
                codeGenerator.AppendLine($"_warp_shuffle_buf[local_index * 2u + 1u] = {storeVal}.y;");
            }
            else
            {
                codeGenerator.AppendLine($"_warp_shuffle_buf[local_index] = {BitcastToU32(storeVal, wgslType)};");
            }
            codeGenerator.AppendLine("workgroupBarrier();");

            // Build load expressions for "self" and "neighbor at local_index + _ws_<sfx>".
            // These strings are WGSL fragments referencing the loop variable _ws_<sfx>.
            string loadSelf, loadNeighbor;
            if (isOzakiF64)
            {
                loadSelf     = $"emu_f64(bitcast<f32>(_warp_shuffle_buf[local_index * 4u]), bitcast<f32>(_warp_shuffle_buf[local_index * 4u + 1u]), bitcast<f32>(_warp_shuffle_buf[local_index * 4u + 2u]), bitcast<f32>(_warp_shuffle_buf[local_index * 4u + 3u]))";
                loadNeighbor = $"emu_f64(bitcast<f32>(_warp_shuffle_buf[(local_index + _ws_{sfx}) * 4u]), bitcast<f32>(_warp_shuffle_buf[(local_index + _ws_{sfx}) * 4u + 1u]), bitcast<f32>(_warp_shuffle_buf[(local_index + _ws_{sfx}) * 4u + 2u]), bitcast<f32>(_warp_shuffle_buf[(local_index + _ws_{sfx}) * 4u + 3u]))";
            }
            else if (is64Bit && wgslType == "emu_f64")
            {
                loadSelf     = $"f64_from_ieee754_bits(_warp_shuffle_buf[local_index * 2u], _warp_shuffle_buf[local_index * 2u + 1u])";
                loadNeighbor = $"f64_from_ieee754_bits(_warp_shuffle_buf[(local_index + _ws_{sfx}) * 2u], _warp_shuffle_buf[(local_index + _ws_{sfx}) * 2u + 1u])";
            }
            else if (is64Bit)
            {
                loadSelf     = $"{wgslType}(_warp_shuffle_buf[local_index * 2u], _warp_shuffle_buf[local_index * 2u + 1u])";
                loadNeighbor = $"{wgslType}(_warp_shuffle_buf[(local_index + _ws_{sfx}) * 2u], _warp_shuffle_buf[(local_index + _ws_{sfx}) * 2u + 1u])";
            }
            else
            {
                loadSelf     = BitcastFromU32("_warp_shuffle_buf[local_index]", wgslType);
                loadNeighbor = BitcastFromU32($"_warp_shuffle_buf[local_index + _ws_{sfx}]", wgslType);
            }

            // Build write-back expressions for self slot after accumulation.
            string writeSelf;
            if (isOzakiF64)
                writeSelf = $"{{ _warp_shuffle_buf[local_index * 4u] = bitcast<u32>(_wr_{sfx}.x); _warp_shuffle_buf[local_index * 4u + 1u] = bitcast<u32>(_wr_{sfx}.y); _warp_shuffle_buf[local_index * 4u + 2u] = bitcast<u32>(_wr_{sfx}.z); _warp_shuffle_buf[local_index * 4u + 3u] = bitcast<u32>(_wr_{sfx}.w); }}";
            else if (is64Bit && wgslType == "emu_f64")
                writeSelf = $"{{ let _wb_{sfx} = f64_to_ieee754_bits(_wr_{sfx}); _warp_shuffle_buf[local_index * 2u] = _wb_{sfx}.x; _warp_shuffle_buf[local_index * 2u + 1u] = _wb_{sfx}.y; }}";
            else if (is64Bit)
                writeSelf = $"{{ _warp_shuffle_buf[local_index * 2u] = _wr_{sfx}.x; _warp_shuffle_buf[local_index * 2u + 1u] = _wr_{sfx}.y; }}";
            else
                writeSelf = $"_warp_shuffle_buf[local_index] = {BitcastToU32($"_wr_{sfx}", wgslType)};";

            // Build load-result expression that reads from warp base (lane 0 of this warp).
            string warpBase0 = "(local_index / workgroup_size.x) * workgroup_size.x";
            string resultExpr;
            if (isOzakiF64)
                resultExpr = $"emu_f64(bitcast<f32>(_warp_shuffle_buf[{warpBase0} * 4u]), bitcast<f32>(_warp_shuffle_buf[{warpBase0} * 4u + 1u]), bitcast<f32>(_warp_shuffle_buf[{warpBase0} * 4u + 2u]), bitcast<f32>(_warp_shuffle_buf[{warpBase0} * 4u + 3u]))";
            else if (is64Bit && wgslType == "emu_f64")
                resultExpr = $"f64_from_ieee754_bits(_warp_shuffle_buf[{warpBase0} * 2u], _warp_shuffle_buf[{warpBase0} * 2u + 1u])";
            else if (is64Bit)
                resultExpr = $"{wgslType}(_warp_shuffle_buf[{warpBase0} * 2u], _warp_shuffle_buf[{warpBase0} * 2u + 1u])";
            else
                resultExpr = BitcastFromU32($"_warp_shuffle_buf[{warpBase0}]", wgslType);

            string accumExpr = GetEmulated64BitAccumExpr(is64Bit, wgslType, wgslAccumOp, $"_wr_{sfx}", $"_wn_{sfx}");
            string assignResult = needsBitcast
                ? $"    {target} = bitcast<{irType}>({resultExpr});"
                : $"    {target} = {resultExpr};";

            // Step 2: binary-tree butterfly — upper half contributes to lower half each round.
            codeGenerator.AppendLine("{");
            codeGenerator.AppendLine($"    var _wr_{sfx} : {wgslType} = {loadSelf};");
            codeGenerator.AppendLine($"    let _wl_{sfx} = local_index % workgroup_size.x;");
            codeGenerator.AppendLine($"    for (var _ws_{sfx} = workgroup_size.x / 2u; _ws_{sfx} > 0u; _ws_{sfx} = _ws_{sfx} / 2u) {{");
            codeGenerator.AppendLine($"        if (_wl_{sfx} < _ws_{sfx}) {{");
            codeGenerator.AppendLine($"            let _wn_{sfx} = {loadNeighbor};");
            codeGenerator.AppendLine($"            _wr_{sfx} = {accumExpr};");
            codeGenerator.AppendLine("        }");
            codeGenerator.AppendLine("        workgroupBarrier();");
            codeGenerator.AppendLine($"        {writeSelf}");
            codeGenerator.AppendLine("        workgroupBarrier();");
            codeGenerator.AppendLine("    }");
            // Step 3: all threads read the final result from their warp's lane-0 slot.
            codeGenerator.AppendLine(assignResult);
            codeGenerator.AppendLine("}");
            codeGenerator.AppendLine("workgroupBarrier();");
        }

        /// <summary>
        /// Generates WGSL code for a group-level reduction (GroupExtensions.Reduce/AllReduce,
        /// ILGroupExtensions.Reduce/AllReduce).
        /// Emits a full cross-subgroup reduction: per-subgroup native reduce (subgroupMax/Min/Add),
        /// then aggregates partial results across all subgroups via the _grp_sg_results workgroup array.
        /// Requires subgroup_id and subgroup_invocation_id builtins (added to kernel signature automatically).
        /// </summary>
        public static void GenerateGroupReduce(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
            => GenerateGroupAllReduce(backend, codeGenerator, value);

        /// <summary>
        /// Core implementation for group-level AllReduce. Emits inline WGSL that:
        /// <list type="number">
        ///   <item>Does a per-subgroup native reduce (subgroupMax / subgroupMin / subgroupAdd).</item>
        ///   <item>Lane 0 of each subgroup stores its partial result to _grp_sg_results[subgroup_id].</item>
        ///   <item>workgroupBarrier() synchronises.</item>
        ///   <item>All threads in subgroup 0 load from _grp_sg_results[their_lane] (padded with identity) and do a
        ///         second subgroup reduce — thread 0 of subgroup 0 then holds the workgroup-wide result.</item>
        ///   <item>Thread 0,0 writes the result back to slot 0; another workgroupBarrier(); all threads read slot 0.</item>
        /// </list>
        /// Sets UsesGroupReduce = true so the kernel header emits _grp_sg_results/atomic vars and the
        /// signature includes subgroup_id / subgroup_size / subgroup_invocation_id.
        /// </summary>
        public static void GenerateGroupAllReduce(WebGPUBackend backend, WGSLCodeGenerator codeGenerator, Value value)
        {
            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-DBG] GenerateGroupAllReduce called, value type={value?.GetType().Name}, isMethodCall={value is MethodCall}");
            if (value is not MethodCall methodCall)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WGSL-DBG] GenerateGroupAllReduce: early exit - not a MethodCall");
                return;
            }

            // Signal that the kernel needs the workgroup-level shared arrays and subgroup_id builtin.
            codeGenerator.UsesGroupReduce = true;

            var target = codeGenerator.LoadIntrinsicValue(value);
            var operand = codeGenerator.LoadIntrinsicValue(methodCall[0].Resolve());
            codeGenerator.Declare(target);

            // Determine the WGSL subgroup operation and identity value from TReduction type argument.
            var srcMethodInfo = methodCall.Target.Source as MethodInfo;
            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-DBG] srcMethodInfo={srcMethodInfo?.Name}, isGeneric={srcMethodInfo?.IsGenericMethod}, genericArgs={string.Join(",", srcMethodInfo?.GetGenericArguments()?.Select(t => t.Name) ?? Array.Empty<string>())}");
            string? wgslOp = GetSubgroupReduceOp(srcMethodInfo);
            string? identityExpr = GetReductionIdentityExpr(srcMethodInfo);

            // Determine the WGSL scalar type for this reduction early (needed for is64Bit check)
            string irType = codeGenerator.TypeGenerator[methodCall.Type];
            string wgslType = codeGenerator.GetReductionWgslType(srcMethodInfo) ?? irType;
            bool needsBitcast = wgslType != irType;
            bool is64Bit = wgslType.StartsWith("emu_"); // emu_i64, emu_u64, emu_f64 are vec2 types

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-DBG] HasSubgroups={backend.HasSubgroups}, wgslOp={wgslOp}, identityExpr={identityExpr}");

            if (is64Bit && wgslOp != null && identityExpr != null)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-DBG] GenerateGroupAllReduce: 64-bit shared-memory reduction, wgslType={wgslType}");
                // For 64-bit emulated types, perform a complete shared-memory reduction
                // since subgroup ops don't support vec2<u32>.
                codeGenerator.UsesWarpShuffleEmulation = true;

                // Determine accumulation op
                string wgslAccumOp;
                if (wgslOp.EndsWith("Max", StringComparison.Ordinal))
                    wgslAccumOp = "max";
                else if (wgslOp.EndsWith("Min", StringComparison.Ordinal))
                    wgslAccumOp = "min";
                else
                    wgslAccumOp = "+";

                string sfx64 = target.Name.Replace("v_", "_").TrimStart('_');

                // Step 1: all threads write their value to shared memory (2 u32 slots per thread)
                string storeVal = needsBitcast ? $"bitcast<{wgslType}>({operand})" : $"{operand}";

                bool isOzakiF64 = wgslType == "emu_f64" && backend.UseOzakiF64Emulation;
                if (isOzakiF64)
                {
                    // Ozaki emu_f64 = vec4<f32>: store all 4 components
                    codeGenerator.AppendLine($"{{ _warp_shuffle_buf[local_index * 4u] = bitcast<u32>({storeVal}.x); _warp_shuffle_buf[local_index * 4u + 1u] = bitcast<u32>({storeVal}.y); _warp_shuffle_buf[local_index * 4u + 2u] = bitcast<u32>({storeVal}.z); _warp_shuffle_buf[local_index * 4u + 3u] = bitcast<u32>({storeVal}.w); }}");
                }
                else if (wgslType == "emu_f64")
                {
                    // Dekker emu_f64 = vec2<f32>: convert to IEEE-754 bits (2 u32 slots)
                    codeGenerator.AppendLine($"{{ let _bits = f64_to_ieee754_bits({storeVal}); _warp_shuffle_buf[local_index * 2u] = _bits.x; _warp_shuffle_buf[local_index * 2u + 1u] = _bits.y; }}");
                }
                else
                {
                    codeGenerator.AppendLine($"_warp_shuffle_buf[local_index * 2u] = {storeVal}.x;");
                    codeGenerator.AppendLine($"_warp_shuffle_buf[local_index * 2u + 1u] = {storeVal}.y;");
                }
                codeGenerator.AppendLine("workgroupBarrier();");

                // Step 2: all threads cooperatively reduce across the workgroup
                string load0;
                string loadN;
                if (isOzakiF64)
                {
                    // Ozaki: reconstruct vec4<f32> from 4 u32 slots
                    load0 = $"emu_f64(bitcast<f32>(_warp_shuffle_buf[0u]), bitcast<f32>(_warp_shuffle_buf[1u]), bitcast<f32>(_warp_shuffle_buf[2u]), bitcast<f32>(_warp_shuffle_buf[3u]))";
                    loadN = $"emu_f64(bitcast<f32>(_warp_shuffle_buf[_ri_{sfx64} * 4u]), bitcast<f32>(_warp_shuffle_buf[_ri_{sfx64} * 4u + 1u]), bitcast<f32>(_warp_shuffle_buf[_ri_{sfx64} * 4u + 2u]), bitcast<f32>(_warp_shuffle_buf[_ri_{sfx64} * 4u + 3u]))";
                }
                else if (wgslType == "emu_f64")
                {
                    // Dekker: convert from IEEE-754 bits (2 u32 slots)
                    load0 = $"f64_from_ieee754_bits(_warp_shuffle_buf[0u], _warp_shuffle_buf[1u])";
                    loadN = $"f64_from_ieee754_bits(_warp_shuffle_buf[_ri_{sfx64} * 2u], _warp_shuffle_buf[_ri_{sfx64} * 2u + 1u])";
                }
                else if (wgslType.Contains("emu_"))
                {
                    load0 = $"{wgslType}(_warp_shuffle_buf[0u], _warp_shuffle_buf[1u])";
                    loadN = $"{wgslType}(_warp_shuffle_buf[_ri_{sfx64} * 2u], _warp_shuffle_buf[_ri_{sfx64} * 2u + 1u])";
                }
                else
                {
                    load0 = $"{wgslType}(_warp_shuffle_buf[0u], _warp_shuffle_buf[1u])";
                    loadN = $"{wgslType}(_warp_shuffle_buf[_ri_{sfx64} * 2u], _warp_shuffle_buf[_ri_{sfx64} * 2u + 1u])";
                }

                codeGenerator.AppendLine("{");
                codeGenerator.AppendLine($"    var _reduce_accum_{sfx64} : {wgslType} = {load0};");
                codeGenerator.AppendLine($"    for (var _ri_{sfx64} : u32 = 1u; _ri_{sfx64} < workgroup_size.x; _ri_{sfx64}++) {{");
                string accumExpr = GetEmulated64BitAccumExpr(true, wgslType, wgslAccumOp, $"_reduce_accum_{sfx64}", loadN);
                codeGenerator.AppendLine($"        _reduce_accum_{sfx64} = {accumExpr};");
                codeGenerator.AppendLine("    }");
                if (needsBitcast)
                    codeGenerator.AppendLine($"    {target} = bitcast<{irType}>(_reduce_accum_{sfx64});");
                else
                    codeGenerator.AppendLine($"    {target} = _reduce_accum_{sfx64};");
                codeGenerator.AppendLine("}");
                codeGenerator.AppendLine("workgroupBarrier();");
                return;
            }

            if (!backend.HasSubgroups || wgslOp == null || identityExpr == null)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WGSL-DBG] GenerateGroupAllReduce: fallback, reason: HasSubgroups={backend.HasSubgroups}, wgslOp={wgslOp}, identityExpr={identityExpr}");
                // Fallback: can't do cross-subgroup reduce without subgroups — emit identity.
                codeGenerator.AppendLine($"{target} = {identityExpr ?? "0"}; // group reduce (subgroups unavailable)");
                return;
            }

            // Generate unique variable names using target name as a suffix to avoid clashes in inlined code.
            string sfx = target.Name.Replace("v_", "_").TrimStart('_');

            // Wrap operand in bitcast if needed (e.g., i32 -> u32 for unsigned reductions)
            string operandExpr = needsBitcast ? $"bitcast<{wgslType}>({operand})" : $"{operand}";

            // === Step 1: Per-subgroup reduction ===
            codeGenerator.AppendLine($"let _sg_part_{sfx} = {wgslOp}({operandExpr}); // per-subgroup partial reduce");

            // === Step 2: Lane 0 of each subgroup stores partial result ===
            codeGenerator.AppendLine($"if (subgroup_invocation_id == 0u) {{");
            if (is64Bit)
            {
                // 64-bit emulated types need 2 consecutive u32 slots per subgroup
                codeGenerator.AppendLine($"    _grp_sg_results[subgroup_id * 2u] = bitcast<u32>(_sg_part_{sfx}.x);");
                codeGenerator.AppendLine($"    _grp_sg_results[subgroup_id * 2u + 1u] = bitcast<u32>(_sg_part_{sfx}.y);");
            }
            else
            {
                codeGenerator.AppendLine($"    _grp_sg_results[subgroup_id] = {BitcastToU32($"_sg_part_{sfx}", wgslType)};");
            }
            codeGenerator.AppendLine($"}}");

            // === Step 3: Synchronise so all subgroup slots are visible ===
            codeGenerator.AppendLine($"workgroupBarrier();");

            // === Step 4: Subgroup 0's threads reduce across all subgroup slots ===
            // Number of subgroups = ceil(workgroup_size.x / subgroup_size)
            // Lane i of subgroup 0 reads slot i (padded with identity if i >= num_subgroups)
            codeGenerator.AppendLine($"let _num_sg_{sfx} = (workgroup_size.x + subgroup_size - 1u) / subgroup_size;");
            if (is64Bit)
            {
                string loadExpr = $"{wgslType}(bitcast<{(wgslType == "emu_f64" ? backend.F64ComponentType : "u32")}>(_grp_sg_results[subgroup_invocation_id * 2u]), bitcast<{(wgslType == "emu_f64" ? backend.F64ComponentType : "u32")}>(_grp_sg_results[subgroup_invocation_id * 2u + 1u]))";
                codeGenerator.AppendLine($"let _sg0_val_{sfx} = select({identityExpr}, {loadExpr},");
            }
            else
            {
                string loadExpr = BitcastFromU32("_grp_sg_results[subgroup_invocation_id]", wgslType);
                codeGenerator.AppendLine($"let _sg0_val_{sfx} = select({identityExpr}, {loadExpr},");
            }
            codeGenerator.AppendLine($"    subgroup_invocation_id < _num_sg_{sfx});");
            codeGenerator.AppendLine($"let _final_{sfx} = {wgslOp}(_sg0_val_{sfx}); // second-level reduce across subgroup slots");

            // === Step 5: Thread (0,0) writes final result back so all threads can read it ===
            codeGenerator.AppendLine($"if (subgroup_id == 0u && subgroup_invocation_id == 0u) {{");
            if (is64Bit)
            {
                codeGenerator.AppendLine($"    _grp_sg_results[0] = bitcast<u32>(_final_{sfx}.x);");
                codeGenerator.AppendLine($"    _grp_sg_results[1] = bitcast<u32>(_final_{sfx}.y);");
            }
            else
            {
                codeGenerator.AppendLine($"    _grp_sg_results[0] = {BitcastToU32($"_final_{sfx}", wgslType)};");
            }
            codeGenerator.AppendLine($"}}");

            // === Step 6: Sync and all threads read the final group-wide result ===
            codeGenerator.AppendLine($"workgroupBarrier();");
            if (is64Bit)
            {
                string comp = wgslType == "emu_f64" ? backend.F64ComponentType : "u32";
                string readExpr = $"{wgslType}(bitcast<{comp}>(_grp_sg_results[0]), bitcast<{comp}>(_grp_sg_results[1]))";
                codeGenerator.AppendLine($"{target} = {(needsBitcast ? $"bitcast<{irType}>({readExpr})" : readExpr)};");
            }
            else
            {
                string readExpr = BitcastFromU32("_grp_sg_results[0]", wgslType);
                codeGenerator.AppendLine($"{target} = {(needsBitcast ? $"bitcast<{irType}>({readExpr})" : readExpr)};");
            };
        }

        /// <summary>
        /// Returns the WGSL identity literal for the IScanReduceOperation TReduction type.
        /// E.g. MaxInt32 → "-2147483648", MinInt32 → "2147483647", AddInt32 → "0".
        /// Returns null if the identity cannot be determined.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2062", Justification = "TReduction is the reduction-operation value type (AddInt32, MaxFloat, ...) that the kernel's own IL passes to an ILGPU.Algorithms Scan/Reduce call. That IL invokes IScanReduceOperation<T>.Identity / CLCommand through a constrained call, so the trimmer keeps this type's implementations of them. Activator.CreateInstance on a value type needs no constructor: it yields the default value.")]
        [UnconditionalSuppressMessage("Trimming", "IL2065", Justification = "TReduction is the reduction-operation value type (AddInt32, MaxFloat, ...) that the kernel's own IL passes to an ILGPU.Algorithms Scan/Reduce call. That IL invokes IScanReduceOperation<T>.Identity / CLCommand through a constrained call, so the trimmer keeps this type's implementations of them. Activator.CreateInstance on a value type needs no constructor: it yields the default value.")]
        private static string? GetReductionIdentityExpr(MethodInfo? sourceMethod)
        {
            if (sourceMethod == null) return null;
            try
            {
                Type[] genericArgs = sourceMethod.IsGenericMethod
                    ? sourceMethod.GetGenericArguments()
                    : null;
                if (genericArgs == null || genericArgs.Length < 2) return null;

                Type treductionType = genericArgs[1];
                var instance = Activator.CreateInstance(treductionType);

                // IScanReduceOperation<T>.Identity property
                var identityProp = treductionType.GetProperty(
                    "Identity",
                    System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);
                if (identityProp == null) return null;

                object? identity = identityProp.GetValue(instance);
                return identity switch
                {
                    int i => i.ToString(),
                    uint u => $"{u}u",
                    float f => float.IsNegativeInfinity(f)
                        ? "_f32_neg_inf()"
                        : float.IsPositiveInfinity(f)
                            ? "_f32_pos_inf()"
                            : float.IsNaN(f)
                                ? "_f32_qnan()"
                                : f == 0f && float.IsNegative(f)
                                    ? "_f32_neg_zero()"
                                    : f.ToString("G9", System.Globalization.CultureInfo.InvariantCulture) + "f",
                    long l => LongToEmuI64(l),
                    ulong ul => ULongToEmuU64(ul),
                    double d => DoubleToEmuF64(d),
                    _ => identity?.ToString() ?? "0",
                };
            }
            catch
            {
                return null;
            }
        }


        /// <summary>
        /// Converts a long value to its WGSL emu_i64 (vec2&lt;u32&gt;) literal representation.
        /// The low 32 bits go in .x, the high 32 bits in .y.
        /// </summary>
        private static string LongToEmuI64(long value)
        {
            ulong bits = unchecked((ulong)value);
            uint lo = (uint)(bits & 0xFFFFFFFF);
            uint hi = (uint)(bits >> 32);
            return $"emu_i64({lo}u, {hi}u)";
        }

        /// <summary>
        /// Converts a ulong value to its WGSL emu_u64 (vec2&lt;u32&gt;) literal representation.
        /// The low 32 bits go in .x, the high 32 bits in .y.
        /// </summary>
        private static string ULongToEmuU64(ulong value)
        {
            uint lo = (uint)(value & 0xFFFFFFFF);
            uint hi = (uint)(value >> 32);
            return $"emu_u64({lo}u, {hi}u)";
        }

        /// <summary>
        /// Converts a double value to a WGSL emu_f64 expression in the active f64 representation (Dekker, Ozaki or
        /// Ieee): its IEEE-754 bit pattern through f64_from_ieee754_bits.
        /// </summary>
        private static string DoubleToEmuF64(double value)
        {
            ulong bits = BitConverter.DoubleToUInt64Bits(value);
            uint lo = (uint)(bits & 0xFFFFFFFF);
            uint hi = (uint)(bits >> 32);
            // The IEEE bit pattern converted into the active representation. It was emu_f64(bitcast<f32>(lo),
            // bitcast<f32>(hi)): the two raw halves taken as Dekker's (hi, lo) floats (a wrong value for anything but
            // 0, e.g. a Max reduction's -double.MaxValue identity) and two arguments for Ozaki's vec4.
            return $"f64_from_ieee754_bits({lo}u, {hi}u)";
        }

        /// <summary>
        /// Extracts the WGSL subgroup operation name from an open or specialized generic
        /// MethodInfo whose second generic argument is a TReduction implementing
        /// IScanReduceOperation, using the CLCommand property ("max", "min", "add").
        /// Returns null if the operation cannot be determined.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2062", Justification = "TReduction is the reduction-operation value type (AddInt32, MaxFloat, ...) that the kernel's own IL passes to an ILGPU.Algorithms Scan/Reduce call. That IL invokes IScanReduceOperation<T>.Identity / CLCommand through a constrained call, so the trimmer keeps this type's implementations of them. Activator.CreateInstance on a value type needs no constructor: it yields the default value.")]
        [UnconditionalSuppressMessage("Trimming", "IL2065", Justification = "TReduction is the reduction-operation value type (AddInt32, MaxFloat, ...) that the kernel's own IL passes to an ILGPU.Algorithms Scan/Reduce call. That IL invokes IScanReduceOperation<T>.Identity / CLCommand through a constrained call, so the trimmer keeps this type's implementations of them. Activator.CreateInstance on a value type needs no constructor: it yields the default value.")]
        private static string? GetSubgroupReduceOp(MethodInfo? sourceMethod)
        {
            if (sourceMethod == null) return null;
            try
            {
                Type[] genericArgs = sourceMethod.IsGenericMethod
                    ? sourceMethod.GetGenericArguments()
                    : null;

                if (genericArgs == null || genericArgs.Length < 2) return null;

                Type treductionType = genericArgs[1];

                // Instantiate the TReduction struct to read CLCommand
                var instance = Activator.CreateInstance(treductionType);
                var clCommandProp = treductionType.GetProperty(
                    "CLCommand",
                    System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);
                if (clCommandProp == null) return null;

                string? clCommand = clCommandProp.GetValue(instance) as string;
                return clCommand switch
                {
                    "max" => "subgroupMax",
                    "min" => "subgroupMin",
                    "add" => "subgroupAdd",
                    "and" => "subgroupAnd",
                    "or"  => "subgroupOr",
                    "xor" => "subgroupXor",
                    _ => null,
                };
            }
            catch
            {
                return null;
            }
        }

        /// <summary>
        /// Maps a WGSL subgroup operation name to its accumulation operator/function string
        /// suitable for use in the shared-memory butterfly emulation.
        /// Returns "+" for add/and/or/xor (infix), "max" or "min" for comparison ops.
        /// Falls back to "+" when wgslOp is null or unrecognised.
        /// </summary>
        private static string GetWarpReduceAccumOp(string? wgslOp) => wgslOp switch
        {
            "subgroupMax" => "max",
            "subgroupMin" => "min",
            _ => "+",
        };

        /// <summary>
        /// Determines the effective WGSL element type for a reduction based on the TReduction
        /// generic type argument (e.g., MaxUInt32 → "u32", MaxFloat32 → "f32").
        /// ILGPU's IR doesn't distinguish i32/u32, so we must inspect TReduction to get
        /// the correct WGSL type for subgroup and atomic operations that are type-sensitive.
        /// Returns null if the type cannot be determined (caller should fall back to TypeGenerator).
        /// </summary>
        private string? GetReductionWgslType(MethodInfo? sourceMethod)
        {
            if (sourceMethod == null || !sourceMethod.IsGenericMethod) return null;
            try
            {
                var genericArgs = sourceMethod.GetGenericArguments();
                if (genericArgs.Length < 2) return null;
                var tReductionName = genericArgs[1].Name; // e.g. "MaxUInt32", "MinFloat32", "AddInt64"

                if (tReductionName.Contains("UInt32")) return "u32";
                if (tReductionName.Contains("Int32")) return "i32";
                if (tReductionName.Contains("Float32")) return "f32";
                if (tReductionName.Contains("UInt64"))
                    return Backend.EnableI64Emulation ? "emu_u64" : "u32";
                if (tReductionName.Contains("Int64"))
                    return Backend.EnableI64Emulation ? "emu_i64" : "i32";
                if (tReductionName.Contains("Float64") || tReductionName.Contains("Double"))
                    return Backend.EnableF64Emulation ? "emu_f64" : "f32";

                return null;
            }
            catch
            {
                return null;
            }
        }

        /// <summary>
        /// Returns the correct accumulation expression for reduce operations.
        /// For 64-bit emulated types, uses emulated math helpers (i64_max, f64_add, etc.)
        /// instead of WGSL built-ins which would do incorrect component-wise operations on vec2.
        /// </summary>
        private static string GetEmulated64BitAccumExpr(bool is64Bit, string wgslType, string wgslAccumOp, string accumVar, string elemExpr)
        {
            if (!is64Bit)
            {
                // Standard 32-bit path
                if (wgslAccumOp == "+")
                    return $"{accumVar} + {elemExpr}";
                else
                    return $"{wgslAccumOp}({accumVar}, {elemExpr})";
            }

            // 64-bit emulated path: use the emulated helper functions
            // wgslType is one of: emu_i64, emu_u64, emu_f64
            string prefix = wgslType switch
            {
                "emu_f64" => "f64",
                "emu_u64" => "u64",
                "emu_i64" => "i64",
                _ => "i64"
            };

            if (wgslAccumOp == "+")
                return $"{prefix}_add({accumVar}, {elemExpr})";
            else if (wgslAccumOp == "max")
                return $"{prefix}_max({accumVar}, {elemExpr})";
            else if (wgslAccumOp == "min")
                return $"{prefix}_min({accumVar}, {elemExpr})";
            else
                return $"{prefix}_add({accumVar}, {elemExpr})"; // fallback to add
        }

        #endregion
    }
}
