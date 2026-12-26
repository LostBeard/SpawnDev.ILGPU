// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.Wasm
//                    WebAssembly Compute Backend for Blazor WebAssembly
//
// File: WasmCodeGenerator.cs
//
// Base class for Wasm code generation. Implements IBackendCodeGenerator<StringBuilder>
// to translate ILGPU IR values into WebAssembly binary instructions.
// Each IR value maps to Wasm stack-machine instructions.
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Backends;
using global::ILGPU.Backends.EntryPoints;
using global::ILGPU.IR;
using global::ILGPU.IR.Analyses;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;
using System.Text;

namespace SpawnDev.ILGPU.Wasm.Backend
{
    /// <summary>
    /// Base class for Wasm code generation. Translates ILGPU IR values
    /// into WebAssembly binary instructions using a stack-based model.
    /// Each IR value is assigned a Wasm local variable.
    /// </summary>
    public abstract class WasmCodeGenerator : IBackendCodeGenerator<StringBuilder>
    {
        /// <summary>
        /// Generation arguments for Wasm code generator construction.
        /// </summary>
        public class GeneratorArgs
        {
            /// <summary>The owning Wasm backend.</summary>
            public WasmBackend Backend { get; }
            /// <summary>The kernel entry point.</summary>
            public EntryPoint EntryPoint { get; }
            /// <summary>The kernel's static shared memory allocations.</summary>
            public AllocaKindInformation SharedAllocations { get; }
            /// <summary>The kernel's dynamic shared memory allocations.</summary>
            public AllocaKindInformation DynamicSharedAllocations { get; }

            /// <summary>
            /// Shared data: parameter infos populated by the kernel generator, read by CreateKernel.
            /// </summary>
            public List<WasmParamInfo> ParamInfos { get; set; } = new();

            /// <summary>
            /// Total bytes needed for shared memory allocations (populated by kernel generator).
            /// </summary>
            public int SharedMemorySize { get; set; }

            /// <summary>
            /// Number of barrier synchronization points (populated by kernel generator).
            /// </summary>
            public int BarrierCount { get; set; }

            /// <summary>
            /// Whether this kernel uses shared memory or barriers (populated by kernel generator).
            /// </summary>
            public bool HasBarriers { get; set; }

            /// <summary>
            /// Dynamic shared memory element size in bytes (populated by kernel generator).
            /// </summary>
            public int DynamicSharedElementSize { get; set; }
            /// <summary>
            /// Per-thread scratch bytes (fiber state spills, local allocations, helper regions),
            /// rounded up to 8 bytes by <c>CreateKernel</c>.
            /// </summary>
            public int ScratchPerThread { get; set; }
            /// <summary>
            /// Number of extra function imports beyond math (e.g., jsAtomicsWait).
            /// Used by AssignHelperFunctionIndices to compute correct function indices.
            /// </summary>
            public int ExtraImportCount { get; set; }

            /// <summary>
            /// Number of phases for fiber dispatch (1 = no barriers, N+1 for N barriers).
            /// Set to 1 when helpers have internal barriers (can't use fiber dispatch).
            /// </summary>
            public int PhaseCount { get; set; } = 1;

            /// <summary>
            /// Whether any helper function has internal barriers.
            /// When true, fiber-based phase dispatch is used for helper calls.
            /// </summary>
            public bool HelpersHaveBarriers { get; set; }

            /// <summary>
            /// Helper function methods and their allocas, keyed by Method.
            /// Populated during compilation so the kernel generator can inline them.
            /// </summary>
            public Dictionary<Method, Allocas> HelperMethods { get; } = new();

            /// <summary>
            /// Maps multi-block helper methods to their Wasm function indices.
            /// Populated during CreateKernelCodeGenerator so the kernel generator
            /// can emit 'call' instructions instead of nested state machines.
            /// </summary>
            public Dictionary<Method, int> HelperFunctionIndices { get; } = new();

            /// <summary>
            /// Pre-computed barrier counts per multi-block helper method.
            /// Each Barrier IR value counts as 1, each Broadcast as 2.
            /// </summary>
            public Dictionary<Method, int> HelperBarrierCounts { get; } = new();

            /// <summary>
            /// Whether the kernel, with what it calls, waits both for its warp and for its group. Warps may then arrive at a barrier of the
            /// group in different phases, and the dispatcher keeps the threads there until no thread waits for its warp any more.
            /// </summary>
            public bool WaitsForWarpAndGroup { get; set; }

            /// <summary>
            /// Estimated scratch size per helper (bytes). Used by kernel to offset
            /// scratch for each helper call so they don't overlap.
            /// </summary>
            public Dictionary<Method, int> HelperScratchEstimates { get; } = new();

            /// <summary>
            /// Ordered list of multi-block helper methods, for deterministic
            /// function index assignment and module emission order.
            /// </summary>
            public List<Method> HelperFunctionOrder { get; } = new();

            /// <summary>
            /// First IR kernel parameter index for user args at dispatch args[paramIdx].
            /// Matches codegen <c>SetupParameters</c> startIdx: 1 when param[0] is the
            /// implicit Index mapped to globalIdx, 0 when param[0] is e.g. LongIndex1D
            /// extent (GridStrideLoopKernel) or an explicit body struct.
            /// </summary>
            public int IrUserParamIndexOffset { get; set; }

            /// <summary>
            /// Creates the generator arguments for one kernel compilation.
            /// </summary>
            /// <param name="backend">The owning Wasm backend.</param>
            /// <param name="entryPoint">The kernel entry point.</param>
            /// <param name="sharedAllocations">The kernel's static shared memory allocations.</param>
            /// <param name="dynamicSharedAllocations">The kernel's dynamic shared memory allocations.</param>
            public GeneratorArgs(
                WasmBackend backend,
                EntryPoint entryPoint,
                AllocaKindInformation sharedAllocations,
                AllocaKindInformation dynamicSharedAllocations)
            {
                Backend = backend;
                EntryPoint = entryPoint;
                SharedAllocations = sharedAllocations;
                DynamicSharedAllocations = dynamicSharedAllocations;
            }
        }

        #region Fields

        /// <summary>The generator arguments shared by all generators of the kernel.</summary>
        protected readonly GeneratorArgs _generatorArgs;
        /// <summary>The IR method this generator emits.</summary>
        protected internal readonly Method Method;
        /// <summary>The allocations of <see cref="Method"/>.</summary>
        protected readonly Allocas Allocas;

        /// <summary>
        /// The Wasm instruction byte stream for the current function body.
        /// </summary>
        internal readonly List<byte> Code = new();

        /// <summary>
        /// Local variables for the Wasm function (params + locals).
        /// Maps ILGPU Value to Wasm local index.
        /// </summary>
        protected readonly Dictionary<string, uint> _localMap = new();

        /// <summary>
        /// Wasm local variable declarations (type only, separate from params).
        /// </summary>
        internal readonly List<WasmLocal> _locals = new();

        /// <summary>
        /// Next available local index (starts after function params).
        /// </summary>
        internal uint _nextLocalIndex = 0;

        /// <summary>
        /// Number of function parameters.
        /// </summary>
        internal uint _paramCount = 0;

        /// <summary>
        /// Maps imported math function names to their Wasm function indices.
        /// Populated by the backend during module construction.
        /// </summary>
        internal Dictionary<string, uint> MathImports { get; set; } = new();

        #endregion

        #region Constructor

        /// <summary>
        /// Initializes the generator for one method.
        /// </summary>
        /// <param name="args">The generator arguments shared by all generators of the kernel.</param>
        /// <param name="method">The method to generate.</param>
        /// <param name="allocas">The method's allocations.</param>
        public WasmCodeGenerator(
            in GeneratorArgs args,
            Method method,
            Allocas allocas)
        {
            _generatorArgs = args;
            Method = method;
            Allocas = allocas;
        }

        #endregion

        #region Variable Management

        /// <summary>
        /// Allocates a new Wasm local variable for the given IR value.
        /// Returns the local index.
        /// </summary>
        protected uint AllocateLocal(Value value, byte wasmType = WasmOpCodes.I32)
        {
            var key = GetValueKey(value);
            if (_localMap.TryGetValue(key, out var existing))
            {
                TouchLocal(existing);
                return existing;
            }

            uint index = _nextLocalIndex++;
            _localMap[key] = index;
            // Only add to _locals if this is beyond the parameter range
            if (index >= _paramCount)
            {
                _locals.Add(new WasmLocal { Count = 1, Type = wasmType });
                string typeName = wasmType switch { WasmOpCodes.I32 => "i32", WasmOpCodes.I64 => "i64", WasmOpCodes.F32 => "f32", WasmOpCodes.F64 => "f64", _ => $"0x{wasmType:X2}" };
                if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-Local] AllocateLocal: local_{index} = {typeName} (key={key}, IR={value.GetType().Name}, IRType={value.Type})");
            }
            TouchLocal(index);
            return index;
        }

        /// <summary>
        /// Gets the local index for an already-allocated value.
        /// </summary>
        protected uint GetLocal(Value value)
        {
            var key = GetValueKey(value);
            if (_localMap.TryGetValue(key, out var index))
            {
                TouchLocal(index);
                return index;
            }

            // Auto-allocate if not found
            return AllocateLocal(value, GetWasmType(value));
        }

        #region Spill liveness tracking (2026-06-11, Seven)
        // Yields (fiber state save/restore) happen ONLY at state-machine block
        // boundaries - a local touched in exactly ONE state block can never be live
        // across a yield and never needs spilling. Touches funnel through GetLocal /
        // AllocateLocal (every IR-value read and write); anonymous locals
        // (AllocateNewLocal) have no analyzable IR uses and stay always-spill.

        /// <summary>First state-machine block index each local was touched in.</summary>
        protected readonly Dictionary<uint, int> _localFirstState = new();
        /// <summary>Locals touched in more than one state block (live across a yield).</summary>
        protected readonly HashSet<uint> _localCrossesState = new();
        /// <summary>Anonymous (non-IR) locals - conservatively always spilled.</summary>
        protected readonly HashSet<uint> _localManual = new();
        /// <summary>The state-machine block index currently being emitted (kernel gen overrides).</summary>
        protected virtual int CurrentStateIndex => 0;

        /// <summary>
        /// Records that <paramref name="index"/> is used in the current state-machine block. A local
        /// used in more than one block is marked as live across a yield (see <see cref="LocalNeedsSpill"/>).
        /// </summary>
        /// <param name="index">The Wasm local index.</param>
        protected void TouchLocal(uint index)
        {
            if (_localFirstState.TryGetValue(index, out var first))
            {
                if (first != CurrentStateIndex)
                    _localCrossesState.Add(index);
            }
            else
            {
                _localFirstState[index] = CurrentStateIndex;
            }
        }

        /// <summary>True if this local must be included in yield save/restore.</summary>
        protected bool LocalNeedsSpill(uint index)
            => _localCrossesState.Contains(index) || _localManual.Contains(index);

        #endregion

        /// <summary>
        /// Gets a unique key for a value (used for local variable mapping).
        /// </summary>
        protected string GetValueKey(Value value)
        {
            return $"v_{value.Id}";
        }

        /// <summary>
        /// Gets the Wasm type for an ILGPU value.
        /// </summary>
        protected byte GetWasmType(Value value)
        {
            return GetWasmTypeFromIR(value.Type);
        }

        /// <summary>
        /// Maps an ILGPU IR type to a Wasm value type.
        /// </summary>
        protected static byte GetWasmTypeFromIR(TypeNode type)
        {
            if (type is PaddingType padding)
                type = padding.PrimitiveType;
            if (type is PrimitiveType pt)
            {
                return pt.BasicValueType switch
                {
                    BasicValueType.Int1 => WasmOpCodes.I32,
                    BasicValueType.Int8 => WasmOpCodes.I32,
                    BasicValueType.Int16 => WasmOpCodes.I32,
                    BasicValueType.Int32 => WasmOpCodes.I32,
                    BasicValueType.Int64 => WasmOpCodes.I64,
                    BasicValueType.Float16 => WasmOpCodes.F32,
                    BasicValueType.BFloat16 => WasmOpCodes.F32, // bf16 promoted to f32 for compute
                    BasicValueType.Float8E4M3 => WasmOpCodes.F32, // FP8 promoted to f32 for compute
                    BasicValueType.Float8E5M2 => WasmOpCodes.F32,
                    BasicValueType.Float4E2M1 => WasmOpCodes.F32, // FP4 promoted to f32 for compute
                    BasicValueType.Float32 => WasmOpCodes.F32,
                    BasicValueType.Float64 => WasmOpCodes.F64,
                    _ => WasmOpCodes.I32,
                };
            }
            // Pointers, views, structs → i32 (memory offset)
            return WasmOpCodes.I32;
        }

        /// <summary>
        /// Gets the element size in bytes for a basic value type.
        /// </summary>
        protected static int GetElementSize(BasicValueType type)
        {
            return type switch
            {
                BasicValueType.Int1 => 1,
                BasicValueType.Int8 => 1,
                BasicValueType.Int16 => 2,
                BasicValueType.Int32 => 4,
                BasicValueType.Int64 => 8,
                BasicValueType.Float16 => 2,
                BasicValueType.BFloat16 => 2, // bf16: 2-byte storage
                BasicValueType.Float8E4M3 => 1, // FP8: 1-byte storage
                BasicValueType.Float8E5M2 => 1,
                BasicValueType.Float4E2M1 => 1, // FP4: 1-byte storage (4-bit value in low nibble)
                BasicValueType.Float32 => 4,
                BasicValueType.Float64 => 8,
                _ => 4,
            };
        }

        #endregion

        #region Emit Helpers

        /// <summary>
        /// Pushes the value of a Wasm local onto the stack.
        /// </summary>
        protected void EmitGetLocal(Value value)
        {
            WasmModuleBuilder.EmitLocalGet(Code, GetLocal(value));
        }

        /// <summary>
        /// Pops the stack and stores into a Wasm local.
        /// </summary>
        protected void EmitSetLocal(Value value)
        {
            WasmModuleBuilder.EmitLocalSet(Code, GetLocal(value));
        }

        /// <summary>
        /// Pushes a local by index.
        /// </summary>
        protected void EmitGetLocalByIndex(uint index)
        {
            WasmModuleBuilder.EmitLocalGet(Code, index);
        }

        /// <summary>
        /// Gets the actual Wasm type of a local variable by its index.
        /// Parameters (indices &lt; _paramCount) use the kernel generator's recorded parameter
        /// types when available, otherwise i32.
        /// Declared locals are looked up from _locals.
        /// </summary>
        protected byte GetLocalType(uint localIndex)
        {
            // Check if the kernel function generator has param type info
            if (this is WasmKernelFunctionGenerator kfg
                && localIndex < (uint)kfg.FuncParamTypes.Count)
            {
                return kfg.FuncParamTypes[(int)localIndex];
            }

            if (localIndex < (uint)_paramCount)
                return WasmOpCodes.I32; // default for params without explicit type info

            int localOffset = (int)localIndex - (int)_paramCount;
            if (localOffset >= 0 && localOffset < _locals.Count)
                return _locals[localOffset].Type;

            return WasmOpCodes.I32; // fallback
        }

        /// <summary>
        /// Leaves log(value) / log(newBase) on the stack (both f64 locals), as Math.Log(value, newBase) computes it: NaN for the base 1, and
        /// for the bases 0 and +infinity unless the value is 1.
        /// </summary>
        /// <param name="value">The local of the value.</param>
        /// <param name="newBase">The local of the base.</param>
        /// <param name="logImport">The imported logarithm.</param>
        protected void EmitLogToBase(uint value, uint newBase, uint logImport)
        {
            var divisor = AllocateNewLocal(WasmOpCodes.F64);
            WasmModuleBuilder.EmitLocalGet(Code, value);
            WasmModuleBuilder.EmitCall(Code, logImport);
            WasmModuleBuilder.EmitF64Const(Code, double.NaN);
            WasmModuleBuilder.EmitLocalGet(Code, newBase);
            WasmModuleBuilder.EmitCall(Code, logImport);
            WasmModuleBuilder.EmitLocalTee(Code, divisor);
            // the logarithm of the base is 0, or infinite and the value is not 1
            WasmModuleBuilder.EmitLocalGet(Code, divisor);
            WasmModuleBuilder.EmitF64Const(Code, 0.0);
            Code.Add(WasmOpCodes.F64Eq);
            WasmModuleBuilder.EmitLocalGet(Code, divisor);
            Code.Add(WasmOpCodes.F64Abs);
            WasmModuleBuilder.EmitF64Const(Code, double.PositiveInfinity);
            Code.Add(WasmOpCodes.F64Eq);
            WasmModuleBuilder.EmitLocalGet(Code, value);
            WasmModuleBuilder.EmitF64Const(Code, 1.0);
            Code.Add(WasmOpCodes.F64Ne);
            Code.Add(WasmOpCodes.I32And);
            Code.Add(WasmOpCodes.I32Or);
            Code.Add(WasmOpCodes.Select);
            Code.Add(WasmOpCodes.F64Div);
        }

        /// <summary>
        /// Allocates a new anonymous local variable (not tied to an IR Value).
        /// Anonymous locals are conservatively ALWAYS-SPILL (no IR uses to analyze).
        /// </summary>
        protected uint AllocateNewLocal(byte wasmType)
        {
            uint index = _nextLocalIndex++;
            _locals.Add(new WasmLocal { Count = 1, Type = wasmType });
            _localManual.Add(index);
            return index;
        }

        /// <summary>
        /// Emits a typed memory load from the address on the stack.
        /// </summary>
        protected virtual void EmitTypedLoad(byte wasmType)
        {
            switch (wasmType)
            {
                case WasmOpCodes.I32: WasmModuleBuilder.EmitLoad(Code, WasmOpCodes.I32Load, 2, 0); break;
                case WasmOpCodes.I64: WasmModuleBuilder.EmitLoad(Code, WasmOpCodes.I64Load, 3, 0); break;
                case WasmOpCodes.F32: WasmModuleBuilder.EmitLoad(Code, WasmOpCodes.F32Load, 2, 0); break;
                case WasmOpCodes.F64: WasmModuleBuilder.EmitLoad(Code, WasmOpCodes.F64Load, 3, 0); break;
            }
        }

        /// <summary>
        /// Emits a typed memory store (address and value should already be on the stack).
        /// </summary>
        protected virtual void EmitTypedStore(byte wasmType)
        {
            switch (wasmType)
            {
                case WasmOpCodes.I32: WasmModuleBuilder.EmitStore(Code, WasmOpCodes.I32Store, 2, 0); break;
                case WasmOpCodes.I64: WasmModuleBuilder.EmitStore(Code, WasmOpCodes.I64Store, 3, 0); break;
                case WasmOpCodes.F32: WasmModuleBuilder.EmitStore(Code, WasmOpCodes.F32Store, 2, 0); break;
                case WasmOpCodes.F64: WasmModuleBuilder.EmitStore(Code, WasmOpCodes.F64Store, 3, 0); break;
            }
        }

        /// <summary>
        /// Emits a default (zero) value for the given Wasm type onto the stack.
        /// </summary>
        protected void EmitDefaultValue(byte wasmType)
        {
            switch (wasmType)
            {
                case WasmOpCodes.I32: WasmModuleBuilder.EmitI32Const(Code, 0); break;
                case WasmOpCodes.I64: WasmModuleBuilder.EmitI64Const(Code, 0); break;
                case WasmOpCodes.F32: WasmModuleBuilder.EmitF32Const(Code, 0.0f); break;
                case WasmOpCodes.F64: WasmModuleBuilder.EmitF64Const(Code, 0.0); break;
                default: WasmModuleBuilder.EmitI32Const(Code, 0); break;
            }
        }

        #endregion

        #region IBackendCodeGenerator<StringBuilder>

        /// <summary>Writes nothing; Wasm modules have no text header.</summary>
        /// <param name="builder">The kernel text builder.</param>
        public virtual void GenerateHeader(StringBuilder builder) { }

        /// <summary>Generates the Wasm instruction stream for this function into <see cref="Code"/>.</summary>
        public abstract void GenerateCode();

        /// <summary>Writes nothing; constants are emitted inline as instructions.</summary>
        /// <param name="builder">The kernel text builder.</param>
        public virtual void GenerateConstants(StringBuilder builder) { }

        /// <summary>
        /// Appends a one-line comment with the function body size and local count to the text
        /// builder. The binary body itself is assembled by <see cref="WasmBackend"/>.
        /// </summary>
        /// <param name="builder">The kernel text builder.</param>
        public virtual void Merge(StringBuilder builder)
        {
            builder.AppendLine($"// Wasm function body: {Code.Count} bytes, {_locals.Count} locals");
        }

        #endregion

        #region IBackendCodeGenerator — all required method implementations

        // Arithmetic
        /// <summary>
        /// Emits a unary arithmetic operation inline with Wasm opcodes or short instruction sequences
        /// (neg, not, abs, sqrt, floor, ceiling, popcnt, clz, ctz, NaN/Inf/finite checks) and the JS
        /// <c>Math</c> imports (through f64) for transcendental functions.
        /// </summary>
        /// <param name="value">The unary arithmetic value.</param>
        public virtual void GenerateCode(UnaryArithmeticValue value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            var src = value.Value.Resolve();
            var wasmType = GetWasmType(value);

            switch (value.Kind)
            {
                case UnaryArithmeticKind.Neg:
                    EmitGetLocal(src);
                    if (wasmType == WasmOpCodes.F32) Code.Add(WasmOpCodes.F32Neg);
                    else if (wasmType == WasmOpCodes.F64) Code.Add(WasmOpCodes.F64Neg);
                    else if (wasmType == WasmOpCodes.I64)
                    {
                        WasmModuleBuilder.EmitLocalSet(Code, target);
                        WasmModuleBuilder.EmitI64Const(Code, 0);
                        WasmModuleBuilder.EmitLocalGet(Code, target);
                        Code.Add(WasmOpCodes.I64Sub);
                    }
                    else
                    {
                        WasmModuleBuilder.EmitLocalSet(Code, target);
                        WasmModuleBuilder.EmitI32Const(Code, 0);
                        WasmModuleBuilder.EmitLocalGet(Code, target);
                        Code.Add(WasmOpCodes.I32Sub);
                    }
                    break;
                case UnaryArithmeticKind.Not:
                    EmitGetLocal(src);
                    if (value.BasicValueType == BasicValueType.Int1)
                    {
                        // Logical not of a bool (an i32 holding 0 or 1): `x ^ -1` gives -1 / -2,
                        // BOTH non-zero, so `!flag` was always true. Seen as a bool PARAMETER of a
                        // [NoInlining] helper (Blake2b.Compress's isLastBlock) - an inlined call
                        // folds the constant away and never reaches this.
                        Code.Add(WasmOpCodes.I32Eqz);
                    }
                    else if (wasmType == WasmOpCodes.I64)
                    {
                        WasmModuleBuilder.EmitI64Const(Code, -1);
                        Code.Add(WasmOpCodes.I64Xor);
                    }
                    else
                    {
                        WasmModuleBuilder.EmitI32Const(Code, -1);
                        Code.Add(WasmOpCodes.I32Xor);
                    }
                    break;
                case UnaryArithmeticKind.Abs:
                    EmitGetLocal(src);
                    if (wasmType == WasmOpCodes.F32) Code.Add(WasmOpCodes.F32Abs);
                    else if (wasmType == WasmOpCodes.F64) Code.Add(WasmOpCodes.F64Abs);
                    else if (wasmType == WasmOpCodes.I64)
                    {
                        // abs(x) = (x ^ (x >> 63)) - (x >> 63)
                        WasmModuleBuilder.EmitLocalTee(Code, target);
                        WasmModuleBuilder.EmitLocalGet(Code, target);
                        WasmModuleBuilder.EmitI64Const(Code, 63);
                        Code.Add(WasmOpCodes.I64ShrS);
                        Code.Add(WasmOpCodes.I64Xor);
                        WasmModuleBuilder.EmitLocalGet(Code, target);
                        WasmModuleBuilder.EmitI64Const(Code, 63);
                        Code.Add(WasmOpCodes.I64ShrS);
                        Code.Add(WasmOpCodes.I64Sub);
                    }
                    else
                    {
                        // abs(x) = (x ^ (x >> 31)) - (x >> 31)
                        WasmModuleBuilder.EmitLocalTee(Code, target);
                        WasmModuleBuilder.EmitLocalGet(Code, target);
                        WasmModuleBuilder.EmitI32Const(Code, 31);
                        Code.Add(WasmOpCodes.I32ShrS);
                        Code.Add(WasmOpCodes.I32Xor);
                        WasmModuleBuilder.EmitLocalGet(Code, target);
                        WasmModuleBuilder.EmitI32Const(Code, 31);
                        Code.Add(WasmOpCodes.I32ShrS);
                        Code.Add(WasmOpCodes.I32Sub);
                    }
                    break;
                // Native Wasm float ops
                case UnaryArithmeticKind.SqrtF:
                    EmitGetLocal(src);
                    Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Sqrt : WasmOpCodes.F32Sqrt);
                    break;
                case UnaryArithmeticKind.FloorF:
                    EmitGetLocal(src);
                    Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Floor : WasmOpCodes.F32Floor);
                    break;
                case UnaryArithmeticKind.CeilingF:
                    EmitGetLocal(src);
                    Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Ceil : WasmOpCodes.F32Ceil);
                    break;
                // Math imports (f64 -> f64)
                case UnaryArithmeticKind.SinF:
                case UnaryArithmeticKind.CosF:
                case UnaryArithmeticKind.TanF:
                case UnaryArithmeticKind.AsinF:
                case UnaryArithmeticKind.AcosF:
                case UnaryArithmeticKind.AtanF:
                case UnaryArithmeticKind.SinhF:
                case UnaryArithmeticKind.CoshF:
                case UnaryArithmeticKind.TanhF:
                case UnaryArithmeticKind.ExpF:
                case UnaryArithmeticKind.Exp2F:
                case UnaryArithmeticKind.LogF:
                case UnaryArithmeticKind.Log2F:
                case UnaryArithmeticKind.Log10F:
                    {
                        string mathName = value.Kind switch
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
                            UnaryArithmeticKind.Log10F => "log", // log10(x) = log(x) / log(10)
                            _ => "sin"
                        };
                        EmitGetLocal(src);
                        // Convert f32 to f64 for the import if needed
                        if (wasmType == WasmOpCodes.F32)
                            Code.Add(WasmOpCodes.F64PromoteF32);
                        if (MathImports.TryGetValue(mathName, out var funcIdx))
                            WasmModuleBuilder.EmitCall(Code, funcIdx);
                        // Convert result back to f32 if needed
                        // For Log10F, divide by ln(10) ≈ 2.302585092994046
                        if (value.Kind == UnaryArithmeticKind.Log10F)
                        {
                            WasmModuleBuilder.EmitF64Const(Code, 2.302585092994046);
                            Code.Add(WasmOpCodes.F64Div);
                        }
                        if (wasmType == WasmOpCodes.F32)
                            Code.Add(WasmOpCodes.F32DemoteF64);
                        break;
                    }
                case UnaryArithmeticKind.RcpF:
                    if (wasmType == WasmOpCodes.F64)
                    {
                        WasmModuleBuilder.EmitF64Const(Code, 1.0);
                        EmitGetLocal(src);
                        Code.Add(WasmOpCodes.F64Div);
                    }
                    else
                    {
                        WasmModuleBuilder.EmitF32Const(Code, 1.0f);
                        EmitGetLocal(src);
                        Code.Add(WasmOpCodes.F32Div);
                    }
                    break;
                case UnaryArithmeticKind.RsqrtF:
                    if (wasmType == WasmOpCodes.F64)
                    {
                        WasmModuleBuilder.EmitF64Const(Code, 1.0);
                        EmitGetLocal(src);
                        Code.Add(WasmOpCodes.F64Sqrt);
                        Code.Add(WasmOpCodes.F64Div);
                    }
                    else
                    {
                        WasmModuleBuilder.EmitF32Const(Code, 1.0f);
                        EmitGetLocal(src);
                        Code.Add(WasmOpCodes.F32Sqrt);
                        Code.Add(WasmOpCodes.F32Div);
                    }
                    break;
                // IsNaN: NaN != NaN is true in IEEE 754. Operates on the SOURCE
                // type (f32/f64), not the result type. `wasmType` here is the
                // RESULT type (i32 for the bool flag) — using it for the comparison
                // opcode would incorrectly emit f32-typed instructions on f64
                // sources, producing "f32.abs expected type f32, found local.get
                // of type f64" Wasm validation errors. Diagnosed 2026-04-29
                // against `BackendTestBase.DoubleIsNaNIntrinsicTest`.
                case UnaryArithmeticKind.IsNaNF:
                {
                    var srcWasmType = GetWasmTypeFromIR(value.Value.Type);
                    EmitGetLocal(src);
                    EmitGetLocal(src);
                    Code.Add(srcWasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Ne : WasmOpCodes.F32Ne);
                    // Result is i32 (0 or 1) but target local may be i32 too — fine for bool
                    break;
                }
                // IsInf: |x| == +Infinity. Same source-type-vs-result-type fix
                // as IsNaN above. The original code keyed off `wasmType` (the
                // i32 result type), so the F64 branch never fired.
                case UnaryArithmeticKind.IsInfF:
                {
                    var srcWasmType = GetWasmTypeFromIR(value.Value.Type);
                    EmitGetLocal(src);
                    Code.Add(srcWasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Abs : WasmOpCodes.F32Abs);
                    if (srcWasmType == WasmOpCodes.F64)
                    {
                        WasmModuleBuilder.EmitF64Const(Code, double.PositiveInfinity);
                        Code.Add(WasmOpCodes.F64Eq);
                    }
                    else
                    {
                        WasmModuleBuilder.EmitF32Const(Code, float.PositiveInfinity);
                        Code.Add(WasmOpCodes.F32Eq);
                    }
                    break;
                }
                // PopCount: native i32.popcnt / i64.popcnt
                // Bit counts are i32 whatever they count: the operand's type decides
                case UnaryArithmeticKind.PopC:
                    EmitGetLocal(src);
                    if (GetWasmType(src) == WasmOpCodes.I64)
                    {
                        Code.Add(WasmOpCodes.I64Popcnt);
                        // PopC always returns i32, wrap i64 result
                        Code.Add(WasmOpCodes.I32WrapI64);
                    }
                    else
                    {
                        Code.Add(WasmOpCodes.I32Popcnt);
                    }
                    break;
                // Count Leading Zeros: native i32.clz / i64.clz
                case UnaryArithmeticKind.CLZ:
                    EmitGetLocal(src);
                    if (GetWasmType(src) == WasmOpCodes.I64)
                    {
                        Code.Add(WasmOpCodes.I64Clz);
                        Code.Add(WasmOpCodes.I32WrapI64);
                    }
                    else
                    {
                        Code.Add(WasmOpCodes.I32Clz);
                    }
                    break;
                // Count Trailing Zeros: native i32.ctz / i64.ctz
                case UnaryArithmeticKind.CTZ:
                    EmitGetLocal(src);
                    if (GetWasmType(src) == WasmOpCodes.I64)
                    {
                        Code.Add(WasmOpCodes.I64Ctz);
                        Code.Add(WasmOpCodes.I32WrapI64);
                    }
                    else
                    {
                        Code.Add(WasmOpCodes.I32Ctz);
                    }
                    break;
                // IsFinite: !(isnan || isinf) → (x == x) && (abs(x) != inf).
                // Same source-type-vs-result-type fix as IsNaN/IsInf above.
                case UnaryArithmeticKind.IsFinF:
                    {
                        var srcWasmType = GetWasmTypeFromIR(value.Value.Type);
                        // Step 1: x == x (false if NaN)
                        EmitGetLocal(src);
                        EmitGetLocal(src);
                        Code.Add(srcWasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Eq : WasmOpCodes.F32Eq);
                        // Step 2: abs(x) != inf (false if ±Inf)
                        EmitGetLocal(src);
                        Code.Add(srcWasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Abs : WasmOpCodes.F32Abs);
                        if (srcWasmType == WasmOpCodes.F64)
                        {
                            WasmModuleBuilder.EmitF64Const(Code, double.PositiveInfinity);
                            Code.Add(WasmOpCodes.F64Ne);
                        }
                        else
                        {
                            WasmModuleBuilder.EmitF32Const(Code, float.PositiveInfinity);
                            Code.Add(WasmOpCodes.F32Ne);
                        }
                        // AND both conditions: isNotNaN && isNotInf
                        Code.Add(WasmOpCodes.I32And);
                        break;
                    }
                default:
                    EmitGetLocal(src);
                    break;
            }

            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Emits an integer width-coercion instruction when <paramref name="srcType"/>
        /// differs from <paramref name="targetType"/> across the i32/i64 boundary
        /// (<c>i64.extend_i32_s</c> widening, <c>i32.wrap_i64</c> narrowing). Assumes the
        /// value to coerce is already on top of the stack. No-op when the types match or
        /// when either side is a float type (callers handle float width separately).
        /// Integer widening uses signed extension to match the codegen default.
        /// </summary>
        private void EmitIntWidthCoercion(byte srcType, byte targetType)
        {
            if (srcType == targetType)
                return;
            if (targetType == WasmOpCodes.I64 && srcType == WasmOpCodes.I32)
                Code.Add(WasmOpCodes.I64ExtendI32S);
            else if (targetType == WasmOpCodes.I32 && srcType == WasmOpCodes.I64)
                Code.Add(WasmOpCodes.I32WrapI64);
        }

        /// <summary>
        /// Emits a binary arithmetic operation. Operands are coerced to the result width, integer
        /// Min/Max use compare + <c>select</c>, Pow/Atan2/binary log call the JS <c>Math</c> imports
        /// (through f64), and float remainder is computed as <c>x - trunc(x / y) * y</c>.
        /// </summary>
        /// <param name="value">The binary arithmetic value.</param>
        public virtual void GenerateCode(BinaryArithmeticValue value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            var left = value.Left.Resolve();
            var right = value.Right.Resolve();
            var wasmType = GetWasmType(value);

            // Handle integer Min/Max specially — Wasm has no i32.min/i64.min instructions
            // Use pattern: left right left right compare select
            if ((value.Kind == BinaryArithmeticKind.Min || value.Kind == BinaryArithmeticKind.Max) &&
                (wasmType == WasmOpCodes.I32 || wasmType == WasmOpCodes.I64))
            {
                // We need: val1 val2 condition → select
                // For Min: if left <= right, return left, else return right
                //   → left right left right i32.le_s select
                // For Max: if left >= right, return left, else return right
                //   → left right left right i32.ge_s select
                var leftLocal = AllocateNewLocal(wasmType);
                var rightLocal = AllocateNewLocal(wasmType);
                // The operands may not already match the result type — e.g. integer
                // Min/Max of a view length (i64) and an i32 index (View.Length is i64,
                // View.IntLength narrows, but ILGPU can feed the raw i64 length into the
                // Min). The general arithmetic path below coerces operands to the result
                // type; the Min/Max select path must do the same, otherwise we copy an
                // i64 value into an i32 temp (or vice-versa) and the module fails to
                // validate ("local.set expected i32 found i64"). Coerce to wasmType
                // (i32<->i64 width) on the way into each temp local.
                EmitGetLocal(left);
                EmitIntWidthCoercion(GetLocalType(GetLocal(left)), wasmType);
                WasmModuleBuilder.EmitLocalSet(Code, leftLocal);
                EmitGetLocal(right);
                EmitIntWidthCoercion(GetLocalType(GetLocal(right)), wasmType);
                WasmModuleBuilder.EmitLocalSet(Code, rightLocal);

                // Push val1 (left), val2 (right)
                WasmModuleBuilder.EmitLocalGet(Code, leftLocal);
                WasmModuleBuilder.EmitLocalGet(Code, rightLocal);
                // Push condition: left compare right
                WasmModuleBuilder.EmitLocalGet(Code, leftLocal);
                WasmModuleBuilder.EmitLocalGet(Code, rightLocal);

                bool isUnsigned = (value.Flags & ArithmeticFlags.Unsigned) == ArithmeticFlags.Unsigned;
                if (wasmType == WasmOpCodes.I32)
                {
                    if (value.Kind == BinaryArithmeticKind.Min)
                        Code.Add(isUnsigned ? WasmOpCodes.I32LeU : WasmOpCodes.I32LeS);
                    else
                        Code.Add(isUnsigned ? WasmOpCodes.I32GeU : WasmOpCodes.I32GeS);
                }
                else // I64
                {
                    if (value.Kind == BinaryArithmeticKind.Min)
                        Code.Add(isUnsigned ? WasmOpCodes.I64LeU : WasmOpCodes.I64LeS);
                    else
                        Code.Add(isUnsigned ? WasmOpCodes.I64GeU : WasmOpCodes.I64GeS);
                }

                Code.Add(WasmOpCodes.Select);
                WasmModuleBuilder.EmitLocalSet(Code, target);
                return;
            }

            // For i64 operations, Wasm requires both operands to be i64.
            // ILGPU IR may provide operands (especially shift amounts) as i32,
            // or struct decomposition may store i64 values in i32 locals.
            // Check the ACTUAL local type to determine if coercion is needed.
            var coerceLeftLocal = GetLocal(left);
            var coerceRightLocal = GetLocal(right);
            var leftActualType = GetLocalType(coerceLeftLocal);
            var rightActualType = GetLocalType(coerceRightLocal);

            EmitGetLocalByIndex(coerceLeftLocal);
            if (wasmType == WasmOpCodes.I64 && leftActualType == WasmOpCodes.I32)
                Code.Add(WasmOpCodes.I64ExtendI32S);
            else if (wasmType == WasmOpCodes.I32 && leftActualType == WasmOpCodes.I64)
                Code.Add(WasmOpCodes.I32WrapI64);

            EmitGetLocalByIndex(coerceRightLocal);
            if (wasmType == WasmOpCodes.I64 && rightActualType == WasmOpCodes.I32)
                Code.Add(WasmOpCodes.I64ExtendI32S);
            else if (wasmType == WasmOpCodes.I32 && rightActualType == WasmOpCodes.I64)
                Code.Add(WasmOpCodes.I32WrapI64);

            // Handle PowF, Atan2F, and BinaryLogF via math imports
            if (value.Kind == BinaryArithmeticKind.PowF || value.Kind == BinaryArithmeticKind.Atan2F ||
                value.Kind == BinaryArithmeticKind.BinaryLogF)
            {
                // BinaryLogF = log(left) / log(right), both args need "log" import
                if (value.Kind == BinaryArithmeticKind.BinaryLogF)
                {
                    if (MathImports.TryGetValue("log", out var logIdx))
                    {
                        // Pop right into temp, call log on left, store; call log on right; divide
                        var rightTemp = AllocateNewLocal(wasmType == WasmOpCodes.F32 ? WasmOpCodes.F64 : wasmType);
                        var leftTemp = AllocateNewLocal(wasmType == WasmOpCodes.F32 ? WasmOpCodes.F64 : wasmType);

                        // Right is on top of stack, left underneath
                        if (wasmType == WasmOpCodes.F32) Code.Add(WasmOpCodes.F64PromoteF32);
                        WasmModuleBuilder.EmitLocalSet(Code, rightTemp);
                        if (wasmType == WasmOpCodes.F32) Code.Add(WasmOpCodes.F64PromoteF32);
                        WasmModuleBuilder.EmitLocalSet(Code, leftTemp);

                        EmitLogToBase(leftTemp, rightTemp, logIdx);
                        if (wasmType == WasmOpCodes.F32) Code.Add(WasmOpCodes.F32DemoteF64);
                        WasmModuleBuilder.EmitLocalSet(Code, target);
                        return;
                    }
                }
                else
                {
                    string mathName = value.Kind == BinaryArithmeticKind.PowF ? "pow" : "atan2";
                    if (MathImports.TryGetValue(mathName, out var funcIdx))
                    {
                        // Left and right are already on stack. The imports expect (f64, f64) -> f64.
                        if (wasmType == WasmOpCodes.F32)
                        {
                            // Promote both f32 → f64, call, demote back
                            WasmModuleBuilder.EmitLocalSet(Code, target); // pop right to target temporarily
                            Code.Add(WasmOpCodes.F64PromoteF32); // promote left
                            WasmModuleBuilder.EmitLocalGet(Code, target);
                            Code.Add(WasmOpCodes.F64PromoteF32); // promote right
                            WasmModuleBuilder.EmitCall(Code, funcIdx);
                            Code.Add(WasmOpCodes.F32DemoteF64);
                        }
                        else
                        {
                            WasmModuleBuilder.EmitCall(Code, funcIdx);
                        }
                        WasmModuleBuilder.EmitLocalSet(Code, target);
                        return;
                    }
                }
            }

            // Handle float Rem (no native Wasm opcode): x % y = x - trunc(x / y) * y
            if (value.Kind == BinaryArithmeticKind.Rem &&
                (wasmType == WasmOpCodes.F32 || wasmType == WasmOpCodes.F64))
            {
                // Left and right are already on the stack.
                // We need: left - trunc(left / right) * right
                // Store left and right in temp locals since we need them multiple times.
                var rightLocal = AllocateNewLocal(wasmType);
                WasmModuleBuilder.EmitLocalSet(Code, rightLocal); // pop right
                var leftLocal = AllocateNewLocal(wasmType);
                WasmModuleBuilder.EmitLocalSet(Code, leftLocal); // pop left

                // result = left - trunc(left / right) * right
                WasmModuleBuilder.EmitLocalGet(Code, leftLocal);
                WasmModuleBuilder.EmitLocalGet(Code, leftLocal);
                WasmModuleBuilder.EmitLocalGet(Code, rightLocal);
                Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Div : WasmOpCodes.F32Div);
                Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Trunc : WasmOpCodes.F32Trunc);
                WasmModuleBuilder.EmitLocalGet(Code, rightLocal);
                Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Mul : WasmOpCodes.F32Mul);
                Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Sub : WasmOpCodes.F32Sub);

                WasmModuleBuilder.EmitLocalSet(Code, target);
                return;
            }

            bool isUnsignedOp = (value.Flags & ArithmeticFlags.Unsigned) == ArithmeticFlags.Unsigned;

            byte opcode = (wasmType, value.Kind, isUnsignedOp) switch
            {
                (WasmOpCodes.I32, BinaryArithmeticKind.Add, _) => WasmOpCodes.I32Add,
                (WasmOpCodes.I32, BinaryArithmeticKind.Sub, _) => WasmOpCodes.I32Sub,
                (WasmOpCodes.I32, BinaryArithmeticKind.Mul, _) => WasmOpCodes.I32Mul,
                (WasmOpCodes.I32, BinaryArithmeticKind.Div, false) => WasmOpCodes.I32DivS,
                (WasmOpCodes.I32, BinaryArithmeticKind.Div, true) => WasmOpCodes.I32DivU,
                (WasmOpCodes.I32, BinaryArithmeticKind.Rem, false) => WasmOpCodes.I32RemS,
                (WasmOpCodes.I32, BinaryArithmeticKind.Rem, true) => WasmOpCodes.I32RemU,
                (WasmOpCodes.I32, BinaryArithmeticKind.And, _) => WasmOpCodes.I32And,
                (WasmOpCodes.I32, BinaryArithmeticKind.Or, _) => WasmOpCodes.I32Or,
                (WasmOpCodes.I32, BinaryArithmeticKind.Xor, _) => WasmOpCodes.I32Xor,
                (WasmOpCodes.I32, BinaryArithmeticKind.Shl, _) => WasmOpCodes.I32Shl,
                (WasmOpCodes.I32, BinaryArithmeticKind.Shr, false) => WasmOpCodes.I32ShrS,
                (WasmOpCodes.I32, BinaryArithmeticKind.Shr, true) => WasmOpCodes.I32ShrU,

                (WasmOpCodes.I64, BinaryArithmeticKind.Add, _) => WasmOpCodes.I64Add,
                (WasmOpCodes.I64, BinaryArithmeticKind.Sub, _) => WasmOpCodes.I64Sub,
                (WasmOpCodes.I64, BinaryArithmeticKind.Mul, _) => WasmOpCodes.I64Mul,
                (WasmOpCodes.I64, BinaryArithmeticKind.Div, false) => WasmOpCodes.I64DivS,
                (WasmOpCodes.I64, BinaryArithmeticKind.Div, true) => WasmOpCodes.I64DivU,
                (WasmOpCodes.I64, BinaryArithmeticKind.And, _) => WasmOpCodes.I64And,
                (WasmOpCodes.I64, BinaryArithmeticKind.Or, _) => WasmOpCodes.I64Or,
                (WasmOpCodes.I64, BinaryArithmeticKind.Xor, _) => WasmOpCodes.I64Xor,
                (WasmOpCodes.I64, BinaryArithmeticKind.Shl, _) => WasmOpCodes.I64Shl,
                (WasmOpCodes.I64, BinaryArithmeticKind.Shr, false) => WasmOpCodes.I64ShrS,
                (WasmOpCodes.I64, BinaryArithmeticKind.Shr, true) => WasmOpCodes.I64ShrU,
                (WasmOpCodes.I64, BinaryArithmeticKind.Rem, false) => WasmOpCodes.I64RemS,
                (WasmOpCodes.I64, BinaryArithmeticKind.Rem, true) => WasmOpCodes.I64RemU,

                (WasmOpCodes.F32, BinaryArithmeticKind.Add, _) => WasmOpCodes.F32Add,
                (WasmOpCodes.F32, BinaryArithmeticKind.Sub, _) => WasmOpCodes.F32Sub,
                (WasmOpCodes.F32, BinaryArithmeticKind.Mul, _) => WasmOpCodes.F32Mul,
                (WasmOpCodes.F32, BinaryArithmeticKind.Div, _) => WasmOpCodes.F32Div,
                (WasmOpCodes.F32, BinaryArithmeticKind.Min, _) => WasmOpCodes.F32Min,
                (WasmOpCodes.F32, BinaryArithmeticKind.Max, _) => WasmOpCodes.F32Max,
                (WasmOpCodes.F32, BinaryArithmeticKind.CopySignF, _) => WasmOpCodes.F32Copysign,

                (WasmOpCodes.F64, BinaryArithmeticKind.Add, _) => WasmOpCodes.F64Add,
                (WasmOpCodes.F64, BinaryArithmeticKind.Sub, _) => WasmOpCodes.F64Sub,
                (WasmOpCodes.F64, BinaryArithmeticKind.Mul, _) => WasmOpCodes.F64Mul,
                (WasmOpCodes.F64, BinaryArithmeticKind.Div, _) => WasmOpCodes.F64Div,
                (WasmOpCodes.F64, BinaryArithmeticKind.Min, _) => WasmOpCodes.F64Min,
                (WasmOpCodes.F64, BinaryArithmeticKind.Max, _) => WasmOpCodes.F64Max,
                (WasmOpCodes.F64, BinaryArithmeticKind.CopySignF, _) => WasmOpCodes.F64Copysign,

                _ => WasmOpCodes.I32Add // fallback
            };

            Code.Add(opcode);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Emits <c>first * second + third</c> as a separate float multiply and add (not fused).
        /// Every ternary kind is lowered this way.
        /// </summary>
        /// <param name="value">The ternary arithmetic value.</param>
        public virtual void GenerateCode(TernaryArithmeticValue value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            var a = value.First.Resolve();
            var b = value.Second.Resolve();
            var c = value.Third.Resolve();
            var wasmType = GetWasmType(value);

            EmitGetLocal(a);
            EmitGetLocal(b);
            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Mul : WasmOpCodes.F32Mul);
            EmitGetLocal(c);
            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Add : WasmOpCodes.F32Add);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        // Comparison
        /// <summary>
        /// Emits a comparison producing an i32 0/1. Operands are widened to a common type, unsigned
        /// flags select the <c>_u</c> integer opcodes, and unordered float comparisons also return
        /// true when either operand is NaN.
        /// </summary>
        /// <param name="value">The comparison.</param>
        public virtual void GenerateCode(CompareValue value)
        {
            var target = AllocateLocal(value, WasmOpCodes.I32);
            var left = value.Left.Resolve();
            var right = value.Right.Resolve();
            var leftType = GetWasmTypeFromIR(left.Type);
            var rightType = GetWasmTypeFromIR(right.Type);

            // Check ACTUAL local types — IR types and local types can diverge
            // (e.g., view.Length is i64 in IR but the local might be i32 or i64)
            var leftLocalIdx = GetLocal(left);
            var rightLocalIdx = GetLocal(right);
            var leftActualType = GetLocalType(leftLocalIdx);
            var rightActualType = GetLocalType(rightLocalIdx);

            // Use the wider type from BOTH IR types and actual local types
            var srcType = (leftType == WasmOpCodes.I64 || rightType == WasmOpCodes.I64
                || leftActualType == WasmOpCodes.I64 || rightActualType == WasmOpCodes.I64)
                ? WasmOpCodes.I64
                : leftType;

            bool isUnsigned = value.IsUnsignedOrUnordered;
            byte extendOp = isUnsigned ? WasmOpCodes.I64ExtendI32U : WasmOpCodes.I64ExtendI32S;

            EmitGetLocalByIndex(leftLocalIdx);
            if (srcType == WasmOpCodes.I64 && leftActualType == WasmOpCodes.I32)
                Code.Add(extendOp);
            // Wrap i64 → i32 if we decided to use i32 comparison but actual is i64
            if (srcType == WasmOpCodes.I32 && leftActualType == WasmOpCodes.I64)
                Code.Add(WasmOpCodes.I32WrapI64);
            EmitGetLocalByIndex(rightLocalIdx);
            if (srcType == WasmOpCodes.I64 && rightActualType == WasmOpCodes.I32)
                Code.Add(extendOp);
            if (srcType == WasmOpCodes.I32 && rightActualType == WasmOpCodes.I64)
                Code.Add(WasmOpCodes.I32WrapI64);
            byte opcode = (srcType, value.Kind, isUnsigned) switch
            {
                (WasmOpCodes.I32, CompareKind.Equal, _) => WasmOpCodes.I32Eq,
                (WasmOpCodes.I32, CompareKind.NotEqual, _) => WasmOpCodes.I32Ne,
                (WasmOpCodes.I32, CompareKind.LessThan, false) => WasmOpCodes.I32LtS,
                (WasmOpCodes.I32, CompareKind.LessThan, true) => WasmOpCodes.I32LtU,
                (WasmOpCodes.I32, CompareKind.LessEqual, false) => WasmOpCodes.I32LeS,
                (WasmOpCodes.I32, CompareKind.LessEqual, true) => WasmOpCodes.I32LeU,
                (WasmOpCodes.I32, CompareKind.GreaterThan, false) => WasmOpCodes.I32GtS,
                (WasmOpCodes.I32, CompareKind.GreaterThan, true) => WasmOpCodes.I32GtU,
                (WasmOpCodes.I32, CompareKind.GreaterEqual, false) => WasmOpCodes.I32GeS,
                (WasmOpCodes.I32, CompareKind.GreaterEqual, true) => WasmOpCodes.I32GeU,

                (WasmOpCodes.I64, CompareKind.Equal, _) => WasmOpCodes.I64Eq,
                (WasmOpCodes.I64, CompareKind.NotEqual, _) => WasmOpCodes.I64Ne,
                (WasmOpCodes.I64, CompareKind.LessThan, false) => WasmOpCodes.I64LtS,
                (WasmOpCodes.I64, CompareKind.LessThan, true) => WasmOpCodes.I64LtU,
                (WasmOpCodes.I64, CompareKind.LessEqual, false) => WasmOpCodes.I64LeS,
                (WasmOpCodes.I64, CompareKind.LessEqual, true) => WasmOpCodes.I64LeU,
                (WasmOpCodes.I64, CompareKind.GreaterThan, false) => WasmOpCodes.I64GtS,
                (WasmOpCodes.I64, CompareKind.GreaterThan, true) => WasmOpCodes.I64GtU,
                (WasmOpCodes.I64, CompareKind.GreaterEqual, false) => WasmOpCodes.I64GeS,
                (WasmOpCodes.I64, CompareKind.GreaterEqual, true) => WasmOpCodes.I64GeU,

                (WasmOpCodes.F32, CompareKind.Equal, _) => WasmOpCodes.F32Eq,
                (WasmOpCodes.F32, CompareKind.NotEqual, _) => WasmOpCodes.F32Ne,
                (WasmOpCodes.F32, CompareKind.LessThan, _) => WasmOpCodes.F32Lt,
                (WasmOpCodes.F32, CompareKind.LessEqual, _) => WasmOpCodes.F32Le,
                (WasmOpCodes.F32, CompareKind.GreaterThan, _) => WasmOpCodes.F32Gt,
                (WasmOpCodes.F32, CompareKind.GreaterEqual, _) => WasmOpCodes.F32Ge,

                (WasmOpCodes.F64, CompareKind.Equal, _) => WasmOpCodes.F64Eq,
                (WasmOpCodes.F64, CompareKind.NotEqual, _) => WasmOpCodes.F64Ne,
                (WasmOpCodes.F64, CompareKind.LessThan, _) => WasmOpCodes.F64Lt,
                (WasmOpCodes.F64, CompareKind.LessEqual, _) => WasmOpCodes.F64Le,
                (WasmOpCodes.F64, CompareKind.GreaterThan, _) => WasmOpCodes.F64Gt,
                (WasmOpCodes.F64, CompareKind.GreaterEqual, _) => WasmOpCodes.F64Ge,

                _ => WasmOpCodes.I32Eq // fallback
            };

            Code.Add(opcode);
            // IEEE 754 unordered float compare: result is TRUE if either operand
            // is NaN, regardless of the underlying ordered op. ILGPU's IR negates
            // `clt+brfalse` to `cge+brtrue [Unordered]`; Wasm's f32.ge / f64.ge
            // are ORDERED so without this OR-with-isnan fixup the bit gets set
            // for NaN inputs (DoubleNaNComparisonTest 2026-04-29). NotEqual is
            // already TRUE for NaN under ordered semantics so it is excluded.
            bool isFloat = srcType == WasmOpCodes.F32 || srcType == WasmOpCodes.F64;
            if (isFloat && value.IsUnsignedOrUnordered && value.Kind != CompareKind.NotEqual)
            {
                byte neOp = srcType == WasmOpCodes.F32 ? WasmOpCodes.F32Ne : WasmOpCodes.F64Ne;
                // Stack: ordered_result(i32). Now compute (isnan(left) || isnan(right) || ordered_result).
                EmitGetLocalByIndex(leftLocalIdx);
                EmitGetLocalByIndex(leftLocalIdx);
                Code.Add(neOp);  // is_nan(left): NaN != NaN under ordered NE
                Code.Add(WasmOpCodes.I32Or);
                EmitGetLocalByIndex(rightLocalIdx);
                EmitGetLocalByIndex(rightLocalIdx);
                Code.Add(neOp);  // is_nan(right)
                Code.Add(WasmOpCodes.I32Or);
            }
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Emits inline Wasm code to convert f16 bits (i32 on stack) to f32.
        /// IEEE 754 half-precision: sign(1) | exponent(5) | mantissa(10)
        /// IEEE 754 single-precision: sign(1) | exponent(8) | mantissa(23)
        /// </summary>
        protected void EmitF16ToF32()
        {
            // Stack has: i32 (f16 bits, 16-bit value)
            // We need to produce: f32
            //
            // Algorithm:
            //   sign = (h >> 15) & 1
            //   exp = (h >> 10) & 0x1F
            //   mant = h & 0x3FF
            //   if exp == 0 && mant == 0: return sign << 31 (±0)
            //   if exp == 0: denormal → normalize
            //   if exp == 31: inf/nan → exp = 255
            //   else: exp = exp + 112 (rebias: -15 + 127)
            //   result = (sign << 31) | (exp << 23) | (mant << 13)
            //
            // Simplified: handle ±0 and normal cases (skip denormals/inf/nan for now)
            var h = AllocateNewLocal(WasmOpCodes.I32);
            var sign = AllocateNewLocal(WasmOpCodes.I32);
            var exp = AllocateNewLocal(WasmOpCodes.I32);
            var mant = AllocateNewLocal(WasmOpCodes.I32);
            var result = AllocateNewLocal(WasmOpCodes.I32);

            WasmModuleBuilder.EmitLocalSet(Code, h);

            // sign = (h >> 15) & 1
            WasmModuleBuilder.EmitLocalGet(Code, h);
            WasmModuleBuilder.EmitI32Const(Code, 15);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 1);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, sign);

            // exp = (h >> 10) & 0x1F
            WasmModuleBuilder.EmitLocalGet(Code, h);
            WasmModuleBuilder.EmitI32Const(Code, 10);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0x1F);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, exp);

            // mant = h & 0x3FF
            WasmModuleBuilder.EmitLocalGet(Code, h);
            WasmModuleBuilder.EmitI32Const(Code, 0x3FF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, mant);

            // if exp == 0 && mant == 0: result = sign << 31 (±0)
            // if exp == 0 && mant != 0: denormal (approximate as 0 for simplicity)
            // if exp == 31: inf/nan → result = (sign<<31) | (0xFF<<23) | (mant<<13)
            // else: result = (sign<<31) | ((exp+112)<<23) | (mant<<13)

            // Start with normal case: (sign<<31) | ((exp+112)<<23) | (mant<<13)
            WasmModuleBuilder.EmitLocalGet(Code, sign);
            WasmModuleBuilder.EmitI32Const(Code, 31);
            Code.Add(WasmOpCodes.I32Shl);

            WasmModuleBuilder.EmitLocalGet(Code, exp);
            WasmModuleBuilder.EmitI32Const(Code, 112);
            Code.Add(WasmOpCodes.I32Add);
            WasmModuleBuilder.EmitI32Const(Code, 23);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);

            WasmModuleBuilder.EmitLocalGet(Code, mant);
            WasmModuleBuilder.EmitI32Const(Code, 13);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalSet(Code, result);

            // Handle exp==0 (zero / SUBNORMAL): value = mant * 2^-24, exact (mant <= 1023 converts exactly, the product
            // is a NORMAL f32 so no flush-to-zero can touch it), then OR in the sign bit (+-0 when mant == 0).
            // Subnormals used to flush to +-0 here - found 2026-10-04 by Half_HalfToFloat_ExactAllPatterns
            // (2046 of 65536 patterns wrong; an FP16-weight model came out 6.9e-5 off onnxruntime on Wasm only).
            WasmModuleBuilder.EmitLocalGet(Code, exp);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, mant);
            Code.Add(WasmOpCodes.F32ConvertI32U);
            WasmModuleBuilder.EmitF32Const(Code, 5.9604644775390625e-8f);   // 2^-24
            Code.Add(WasmOpCodes.F32Mul);
            Code.Add(WasmOpCodes.I32ReinterpretF32);
            WasmModuleBuilder.EmitLocalGet(Code, sign);
            WasmModuleBuilder.EmitI32Const(Code, 31);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalSet(Code, result);
            Code.Add(WasmOpCodes.End);

            // Handle exp==31 (inf/nan): result = (sign<<31) | (0xFF<<23) | (mant<<13)
            WasmModuleBuilder.EmitLocalGet(Code, exp);
            WasmModuleBuilder.EmitI32Const(Code, 31);
            Code.Add(WasmOpCodes.I32Eq);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, sign);
            WasmModuleBuilder.EmitI32Const(Code, 31);
            Code.Add(WasmOpCodes.I32Shl);
            WasmModuleBuilder.EmitI32Const(Code, 0xFF << 23);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalGet(Code, mant);
            WasmModuleBuilder.EmitI32Const(Code, 13);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalSet(Code, result);
            Code.Add(WasmOpCodes.End);

            // f32.reinterpret_i32
            WasmModuleBuilder.EmitLocalGet(Code, result);
            Code.Add(WasmOpCodes.F32ReinterpretI32);
        }

        /// <summary>
        /// Emits inline Wasm code to convert f32 (on stack) to f16 bits (i32).
        /// Truncates mantissa and rebiases exponent.
        /// </summary>
        protected void EmitF32ToF16()
        {
            // Stack: f32. Produce: i32 (f16 bits, low 16). IEEE round-to-nearest-even incl subnormals
            // + overflow-to-Inf - bit-exact to numpy/PyTorch/CUDA/OpenCL and the managed HalfConversion
            // (replaced the old truncate + flush-all-subnormals-to-zero, which diverged from all of them).
            var bits = AllocateNewLocal(WasmOpCodes.I32);
            var sign = AllocateNewLocal(WasmOpCodes.I32);
            var rest = AllocateNewLocal(WasmOpCodes.I32);
            var e = AllocateNewLocal(WasmOpCodes.I32);
            var f32Mant = AllocateNewLocal(WasmOpCodes.I32);
            var result = AllocateNewLocal(WasmOpCodes.I32);
            var done = AllocateNewLocal(WasmOpCodes.I32);
            var signif = AllocateNewLocal(WasmOpCodes.I32);
            var shift = AllocateNewLocal(WasmOpCodes.I32);
            var m = AllocateNewLocal(WasmOpCodes.I32);
            var t = AllocateNewLocal(WasmOpCodes.I32);

            void Get(uint l) => WasmModuleBuilder.EmitLocalGet(Code, l);
            void Set(uint l) => WasmModuleBuilder.EmitLocalSet(Code, l);
            void C(int v) => WasmModuleBuilder.EmitI32Const(Code, v);
            void Op(byte op) => Code.Add(op);

            Op(WasmOpCodes.I32ReinterpretF32); Set(bits);
            // sign = (bits >> 16) & 0x8000
            Get(bits); C(16); Op(WasmOpCodes.I32ShrU); C(0x8000); Op(WasmOpCodes.I32And); Set(sign);
            // rest = bits & 0x7FFFFFFF
            Get(bits); C(0x7FFFFFFF); Op(WasmOpCodes.I32And); Set(rest);
            C(0); Set(result); C(0); Set(done);

            // NaN/Inf: if rest >= 0x7F800000 { result = sign | (rest>0x7F800000 ? 0x7E00 : 0x7C00); done=1 }
            Get(rest); C(0x7F800000); Op(WasmOpCodes.I32GeU);
            Op(WasmOpCodes.If); Op(WasmOpCodes.Void);
                Get(sign);
                C(0x7E00); C(0x7C00); Get(rest); C(0x7F800000); Op(WasmOpCodes.I32GtU); Op(WasmOpCodes.Select);
                Op(WasmOpCodes.I32Or); Set(result);
                C(1); Set(done);
            Op(WasmOpCodes.End);

            // e = ((rest>>23)&0xFF) - 127 ; f32Mant = rest & 0x7FFFFF
            Get(rest); C(23); Op(WasmOpCodes.I32ShrU); C(0xFF); Op(WasmOpCodes.I32And); C(127); Op(WasmOpCodes.I32Sub); Set(e);
            Get(rest); C(0x7FFFFF); Op(WasmOpCodes.I32And); Set(f32Mant);

            // overflow: if !done && e > 15 { result = sign|0x7C00; done=1 }
            Get(done); Op(WasmOpCodes.I32Eqz); Get(e); C(15); Op(WasmOpCodes.I32GtS); Op(WasmOpCodes.I32And);
            Op(WasmOpCodes.If); Op(WasmOpCodes.Void);
                Get(sign); C(0x7C00); Op(WasmOpCodes.I32Or); Set(result); C(1); Set(done);
            Op(WasmOpCodes.End);

            // subnormal: if !done && e < -14
            Get(done); Op(WasmOpCodes.I32Eqz); Get(e); C(-14); Op(WasmOpCodes.I32LtS); Op(WasmOpCodes.I32And);
            Op(WasmOpCodes.If); Op(WasmOpCodes.Void);
                Get(e); C(-25); Op(WasmOpCodes.I32LtS);
                Op(WasmOpCodes.If); Op(WasmOpCodes.Void);
                    Get(sign); Set(result); C(1); Set(done);              // -> +-0
                Op(WasmOpCodes.Else);
                    // signif = f32Mant | 0x800000 ; shift = -1 - e  (in [14,24])
                    Get(f32Mant); C(0x800000); Op(WasmOpCodes.I32Or); Set(signif);
                    C(-1); Get(e); Op(WasmOpCodes.I32Sub); Set(shift);
                    // m = signif >> shift
                    Get(signif); Get(shift); Op(WasmOpCodes.I32ShrU); Set(m);
                    // t = roundBit = (signif >> (shift-1)) & 1
                    Get(signif); Get(shift); C(1); Op(WasmOpCodes.I32Sub); Op(WasmOpCodes.I32ShrU); C(1); Op(WasmOpCodes.I32And); Set(t);
                    // roundUp = roundBit & ( ((signif & ((1<<(shift-1))-1)) != 0) | (m & 1) )
                    //   sticky:
                    Get(signif);
                    C(1); Get(shift); C(1); Op(WasmOpCodes.I32Sub); Op(WasmOpCodes.I32Shl); C(1); Op(WasmOpCodes.I32Sub);
                    Op(WasmOpCodes.I32And); C(0); Op(WasmOpCodes.I32Ne);
                    //   | (m & 1)
                    Get(m); C(1); Op(WasmOpCodes.I32And); Op(WasmOpCodes.I32Or);
                    //   & roundBit
                    Get(t); Op(WasmOpCodes.I32And);
                    Op(WasmOpCodes.If); Op(WasmOpCodes.Void);
                        Get(m); C(1); Op(WasmOpCodes.I32Add); Set(m);
                    Op(WasmOpCodes.End);
                    Get(sign); Get(m); Op(WasmOpCodes.I32Or); Set(result); C(1); Set(done);
                Op(WasmOpCodes.End);
            Op(WasmOpCodes.End);

            // normal: if !done  (e in [-14,15])
            Get(done); Op(WasmOpCodes.I32Eqz);
            Op(WasmOpCodes.If); Op(WasmOpCodes.Void);
                // m = mant10 = f32Mant >> 13
                Get(f32Mant); C(13); Op(WasmOpCodes.I32ShrU); Set(m);
                // result = ((e+15) << 10) | mant10
                Get(e); C(15); Op(WasmOpCodes.I32Add); C(10); Op(WasmOpCodes.I32Shl); Get(m); Op(WasmOpCodes.I32Or); Set(result);
                // t = round = (f32Mant >> 12) & 1
                Get(f32Mant); C(12); Op(WasmOpCodes.I32ShrU); C(1); Op(WasmOpCodes.I32And); Set(t);
                // roundUp = round & ( ((f32Mant & 0xFFF) != 0) | (mant10 & 1) )
                Get(f32Mant); C(0xFFF); Op(WasmOpCodes.I32And); C(0); Op(WasmOpCodes.I32Ne);
                Get(m); C(1); Op(WasmOpCodes.I32And); Op(WasmOpCodes.I32Or);
                Get(t); Op(WasmOpCodes.I32And);
                Op(WasmOpCodes.If); Op(WasmOpCodes.Void);
                    Get(result); C(1); Op(WasmOpCodes.I32Add); Set(result);
                Op(WasmOpCodes.End);
                // result = sign | result
                Get(sign); Get(result); Op(WasmOpCodes.I32Or); Set(result);
            Op(WasmOpCodes.End);

            Get(result);
        }

        // Conversions
        /// <summary>
        /// Emits inline Wasm code to convert bf16 bits (i32, low-16 value on stack) to f32.
        /// bfloat16 is the top 16 bits of an fp32, so a zero-extending left shift by 16
        /// reconstructs the fp32 bit pattern exactly. Mirrors ILGPU.BFloat16 + the WGSL/GLSL helpers.
        /// </summary>
        protected void EmitBF16ToF32()
        {
            // Stack: i32 (bf16 bits). Produce: f32 = reinterpret(bits << 16).
            WasmModuleBuilder.EmitI32Const(Code, 16);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.F32ReinterpretI32);
        }

        /// <summary>
        /// Emits inline Wasm code to convert f32 (on stack) to bf16 bits (i32, low 16).
        /// Round-to-nearest-even truncate with NaN preservation (a naive truncate would collapse
        /// some NaNs to Inf). Mirrors ILGPU.BFloat16 + the WGSL/GLSL helpers byte-for-byte.
        /// </summary>
        protected void EmitF32ToBF16()
        {
            // Stack: f32. Produce: i32 (bf16 bits, low 16).
            var bits = AllocateNewLocal(WasmOpCodes.I32);
            var result = AllocateNewLocal(WasmOpCodes.I32);

            Code.Add(WasmOpCodes.I32ReinterpretF32);
            WasmModuleBuilder.EmitLocalSet(Code, bits);

            // Default (round-to-nearest-even):
            //   lsb = (bits >> 16) & 1
            //   result = ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 16);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 1);
            Code.Add(WasmOpCodes.I32And);            // lsb
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            Code.Add(WasmOpCodes.I32Add);            // bits + lsb
            WasmModuleBuilder.EmitI32Const(Code, 0x7FFF);
            Code.Add(WasmOpCodes.I32Add);            // + 0x7FFF (RNE bias)
            WasmModuleBuilder.EmitI32Const(Code, 16);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0xFFFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, result);

            // NaN override: if ((bits & 0x7FFFFFFF) > 0x7F800000) it is NaN -
            //   result = ((bits >> 16) | 0x0040) & 0xFFFF   (force a mantissa bit so it stays NaN).
            // The masked value is always non-negative, so a signed compare is correct here.
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 0x7FFFFFFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitI32Const(Code, 0x7F800000);
            Code.Add(WasmOpCodes.I32GtS);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 16);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0x0040);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitI32Const(Code, 0xFFFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, result);
            Code.Add(WasmOpCodes.End);

            WasmModuleBuilder.EmitLocalGet(Code, result);
        }

        /// <summary>
        /// Emits inline Wasm to convert an FP8 raw byte (i32, low 8 bits on stack) to f32.
        /// <paramref name="isE4M3"/> selects E4M3FN (1/4/3 bias 7, no Inf) vs E5M2 (1/5/2 bias 15,
        /// IEEE Inf/NaN). Direct port of the managed ConvertFloat8E*M*ToFloat (CPU-verified 0/256,
        /// matches the OpenCL/WGSL/GLSL helpers). The subnormal normalize is UNROLLED (E4M3 &lt;=3,
        /// E5M2 &lt;=2 shifts) so no loop is needed in the linear bytecode - exact, not approximated.
        /// </summary>
        protected void EmitFP8ToF32(bool isE4M3)
        {
            int mantBits = isE4M3 ? 3 : 2;
            int expMask = isE4M3 ? 0x0F : 0x1F;
            int bias = isE4M3 ? 7 : 15;
            int mantMask = isE4M3 ? 0x07 : 0x03;
            int mantShift = 23 - mantBits;          // place mant at top of f32 mantissa (20 or 21)
            int implicitBit = 1 << mantBits;        // 0x08 (E4M3) or 0x04 (E5M2)
            int normShifts = isE4M3 ? 3 : 2;

            var bits = AllocateNewLocal(WasmOpCodes.I32);
            var sign = AllocateNewLocal(WasmOpCodes.I32);
            var expo = AllocateNewLocal(WasmOpCodes.I32);
            var mant = AllocateNewLocal(WasmOpCodes.I32);
            var result = AllocateNewLocal(WasmOpCodes.I32);
            var e = AllocateNewLocal(WasmOpCodes.I32);
            var m = AllocateNewLocal(WasmOpCodes.I32);

            // bits = raw & 0xFF
            WasmModuleBuilder.EmitI32Const(Code, 0xFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, bits);

            // sign = (bits & 0x80) << 24
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 0x80);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitI32Const(Code, 24);
            Code.Add(WasmOpCodes.I32Shl);
            WasmModuleBuilder.EmitLocalSet(Code, sign);

            // expo = (bits >> mantBits) & expMask
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, mantBits);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, expMask);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, expo);

            // mant = bits & mantMask
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, mantMask);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, mant);

            // Default = NORMAL: result = sign | ((expo - bias + 127) << 23) | (mant << mantShift)
            WasmModuleBuilder.EmitLocalGet(Code, sign);
            WasmModuleBuilder.EmitLocalGet(Code, expo);
            WasmModuleBuilder.EmitI32Const(Code, 127 - bias);
            Code.Add(WasmOpCodes.I32Add);
            WasmModuleBuilder.EmitI32Const(Code, 23);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalGet(Code, mant);
            WasmModuleBuilder.EmitI32Const(Code, mantShift);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalSet(Code, result);

            if (isE4M3)
            {
                // E4M3 NaN: (bits & 0x7F) == 0x7F -> result = sign | 0x7FC00000 (quiet NaN)
                WasmModuleBuilder.EmitLocalGet(Code, bits);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F);
                Code.Add(WasmOpCodes.I32And);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F);
                Code.Add(WasmOpCodes.I32Eq);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 0x7FC00000);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                Code.Add(WasmOpCodes.End);
            }

            // expo == 0 -> zero or subnormal
            WasmModuleBuilder.EmitLocalGet(Code, expo);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            {
                // mant == 0 -> result = sign (+-0)
                WasmModuleBuilder.EmitLocalGet(Code, mant);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                Code.Add(WasmOpCodes.Else);
                {
                    // subnormal: e = 127 - bias + 1; m = mant; normalize (unrolled)
                    WasmModuleBuilder.EmitI32Const(Code, 127 - bias + 1);
                    WasmModuleBuilder.EmitLocalSet(Code, e);
                    WasmModuleBuilder.EmitLocalGet(Code, mant);
                    WasmModuleBuilder.EmitLocalSet(Code, m);
                    for (int s = 0; s < normShifts; s++)
                    {
                        // if ((m & implicitBit) == 0) { m <<= 1; e -= 1; }
                        WasmModuleBuilder.EmitLocalGet(Code, m);
                        WasmModuleBuilder.EmitI32Const(Code, implicitBit);
                        Code.Add(WasmOpCodes.I32And);
                        Code.Add(WasmOpCodes.I32Eqz);
                        Code.Add(WasmOpCodes.If);
                        Code.Add(WasmOpCodes.Void);
                        WasmModuleBuilder.EmitLocalGet(Code, m);
                        WasmModuleBuilder.EmitI32Const(Code, 1);
                        Code.Add(WasmOpCodes.I32Shl);
                        WasmModuleBuilder.EmitLocalSet(Code, m);
                        WasmModuleBuilder.EmitLocalGet(Code, e);
                        WasmModuleBuilder.EmitI32Const(Code, 1);
                        Code.Add(WasmOpCodes.I32Sub);
                        WasmModuleBuilder.EmitLocalSet(Code, e);
                        Code.Add(WasmOpCodes.End);
                    }
                    // m &= mantMask; result = sign | (e<<23) | (m<<mantShift)
                    WasmModuleBuilder.EmitLocalGet(Code, sign);
                    WasmModuleBuilder.EmitLocalGet(Code, e);
                    WasmModuleBuilder.EmitI32Const(Code, 23);
                    Code.Add(WasmOpCodes.I32Shl);
                    Code.Add(WasmOpCodes.I32Or);
                    WasmModuleBuilder.EmitLocalGet(Code, m);
                    WasmModuleBuilder.EmitI32Const(Code, mantMask);
                    Code.Add(WasmOpCodes.I32And);
                    WasmModuleBuilder.EmitI32Const(Code, mantShift);
                    Code.Add(WasmOpCodes.I32Shl);
                    Code.Add(WasmOpCodes.I32Or);
                    WasmModuleBuilder.EmitLocalSet(Code, result);
                }
                Code.Add(WasmOpCodes.End);
            }
            Code.Add(WasmOpCodes.End);

            if (!isE4M3)
            {
                // E5M2 expo == 0x1F -> Inf/NaN: result = sign | (0xFF<<23) | (mant<<21)
                WasmModuleBuilder.EmitLocalGet(Code, expo);
                WasmModuleBuilder.EmitI32Const(Code, 0x1F);
                Code.Add(WasmOpCodes.I32Eq);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 0xFF << 23);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalGet(Code, mant);
                WasmModuleBuilder.EmitI32Const(Code, mantShift);
                Code.Add(WasmOpCodes.I32Shl);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                Code.Add(WasmOpCodes.End);
            }

            // f32.reinterpret(result)
            WasmModuleBuilder.EmitLocalGet(Code, result);
            Code.Add(WasmOpCodes.F32ReinterpretI32);
        }

        /// <summary>
        /// Emits inline Wasm to convert f32 (on stack) to an FP8 raw byte (i32, low 8 bits).
        /// RNE rounding; E4M3 saturates finite overflow to +-448 and maps Inf-&gt;NaN; E5M2 overflows
        /// to Inf. Direct port of ConvertFloatToFloat8E*M* (CPU-verified). Subnormal path is
        /// branchless (no loop) - the shift is computed directly.
        /// </summary>
        protected void EmitF32ToFP8(bool isE4M3)
        {
            int mantBits = isE4M3 ? 3 : 2;
            int bias = isE4M3 ? 7 : 15;
            int mantMask = isE4M3 ? 0x07 : 0x03;
            int dropBits = 23 - mantBits;           // f32 mantissa bits dropped (20 or 21)
            int eMax = isE4M3 ? 8 : 15;             // max normal unbiased exponent
            int eMin = isE4M3 ? -6 : -14;           // min normal unbiased exponent

            var bits = AllocateNewLocal(WasmOpCodes.I32);
            var sign = AllocateNewLocal(WasmOpCodes.I32);
            var rest = AllocateNewLocal(WasmOpCodes.I32);
            var f32Exp = AllocateNewLocal(WasmOpCodes.I32);
            var f32Mant = AllocateNewLocal(WasmOpCodes.I32);
            var ev = AllocateNewLocal(WasmOpCodes.I32);
            var result = AllocateNewLocal(WasmOpCodes.I32);
            var signif = AllocateNewLocal(WasmOpCodes.I32);
            var shift = AllocateNewLocal(WasmOpCodes.I32);
            var mtmp = AllocateNewLocal(WasmOpCodes.I32);
            var roundBit = AllocateNewLocal(WasmOpCodes.I32);
            var sticky = AllocateNewLocal(WasmOpCodes.I32);
            var done = AllocateNewLocal(WasmOpCodes.I32); // 1 once result is final

            Code.Add(WasmOpCodes.I32ReinterpretF32);
            WasmModuleBuilder.EmitLocalSet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 0);
            WasmModuleBuilder.EmitLocalSet(Code, done);

            // sign = (bits >> 24) & 0x80
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 24);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0x80);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, sign);

            // rest = bits & 0x7FFFFFFF
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 0x7FFFFFFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, rest);

            // NaN/Inf input handling.
            if (isE4M3)
            {
                // E4M3: rest >= 0x7F800000 (Inf or NaN) -> NaN = sign | 0x7F
                WasmModuleBuilder.EmitLocalGet(Code, rest);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F800000);
                Code.Add(WasmOpCodes.I32GeU);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);
            }
            else
            {
                // E5M2: rest > 0x7F800000 (NaN) -> sign | 0x7F ; rest == 0x7F800000 (Inf) -> sign | 0x7C
                WasmModuleBuilder.EmitLocalGet(Code, rest);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F800000);
                Code.Add(WasmOpCodes.I32GtU);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);
                WasmModuleBuilder.EmitLocalGet(Code, rest);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F800000);
                Code.Add(WasmOpCodes.I32Eq);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 0x7C);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);
            }

            // f32Exp = (rest >> 23) & 0xFF ; f32Mant = rest & 0x7FFFFF ; ev = f32Exp - 127
            WasmModuleBuilder.EmitLocalGet(Code, rest);
            WasmModuleBuilder.EmitI32Const(Code, 23);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0xFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, f32Exp);
            WasmModuleBuilder.EmitLocalGet(Code, rest);
            WasmModuleBuilder.EmitI32Const(Code, 0x7FFFFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, f32Mant);
            WasmModuleBuilder.EmitLocalGet(Code, f32Exp);
            WasmModuleBuilder.EmitI32Const(Code, 127);
            Code.Add(WasmOpCodes.I32Sub);
            WasmModuleBuilder.EmitLocalSet(Code, ev);

            // OVERFLOW. E4M3 (fn): (ev > 8) || (ev==8 && f32Mant > 0x600000) finite overflow -> sign|0x7F (NaN).
            //           E5M2: ev > 15 -> Inf sign|0x7C.
            WasmModuleBuilder.EmitLocalGet(Code, done);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            if (isE4M3)
            {
                // fn: cond = (ev > 8) only. ev==8 is handled by the normal RNE path + its
                // full-signif>=0x7F clamp below (449->448, >464->NaN) - NOT unconditional overflow.
                WasmModuleBuilder.EmitLocalGet(Code, ev);
                WasmModuleBuilder.EmitI32Const(Code, 8);
                Code.Add(WasmOpCodes.I32GtS);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F);   // fn: e>8 overflow -> NaN
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);
            }
            else
            {
                WasmModuleBuilder.EmitLocalGet(Code, ev);
                WasmModuleBuilder.EmitI32Const(Code, 15);
                Code.Add(WasmOpCodes.I32GtS);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 0x7C);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);
            }
            Code.Add(WasmOpCodes.End);

            // UNDERFLOW (subnormal/zero): ev < eMin
            WasmModuleBuilder.EmitLocalGet(Code, done);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, ev);
            WasmModuleBuilder.EmitI32Const(Code, eMin);
            Code.Add(WasmOpCodes.I32LtS);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            {
                // f32Exp == 0 -> +-0 = sign
                WasmModuleBuilder.EmitLocalGet(Code, f32Exp);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);

                // signif = f32Mant | 0x800000 ; shift = (eMin - ev) + dropBits
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, 0x800000);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, signif);
                WasmModuleBuilder.EmitI32Const(Code, eMin);
                WasmModuleBuilder.EmitLocalGet(Code, ev);
                Code.Add(WasmOpCodes.I32Sub);
                WasmModuleBuilder.EmitI32Const(Code, dropBits);
                Code.Add(WasmOpCodes.I32Add);
                WasmModuleBuilder.EmitLocalSet(Code, shift);

                // if shift > 31 -> +-0 (only if not already done)
                WasmModuleBuilder.EmitLocalGet(Code, done);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, shift);
                WasmModuleBuilder.EmitI32Const(Code, 31);
                Code.Add(WasmOpCodes.I32GtS);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);
                Code.Add(WasmOpCodes.End);

                // if still not done: mtmp = signif >> shift; round...
                WasmModuleBuilder.EmitLocalGet(Code, done);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                {
                    // mtmp = signif >> shift
                    WasmModuleBuilder.EmitLocalGet(Code, signif);
                    WasmModuleBuilder.EmitLocalGet(Code, shift);
                    Code.Add(WasmOpCodes.I32ShrU);
                    WasmModuleBuilder.EmitLocalSet(Code, mtmp);
                    // roundBit = (signif >> (shift-1)) & 1
                    WasmModuleBuilder.EmitLocalGet(Code, signif);
                    WasmModuleBuilder.EmitLocalGet(Code, shift);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Sub);
                    Code.Add(WasmOpCodes.I32ShrU);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32And);
                    WasmModuleBuilder.EmitLocalSet(Code, roundBit);
                    // sticky = (signif & ((1<<(shift-1))-1)) != 0
                    WasmModuleBuilder.EmitLocalGet(Code, signif);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    WasmModuleBuilder.EmitLocalGet(Code, shift);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Sub);
                    Code.Add(WasmOpCodes.I32Shl);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Sub);
                    Code.Add(WasmOpCodes.I32And);
                    WasmModuleBuilder.EmitI32Const(Code, 0);
                    Code.Add(WasmOpCodes.I32Ne);
                    WasmModuleBuilder.EmitLocalSet(Code, sticky);
                    // if roundBit==1 && (sticky!=0 || (mtmp&1)) -> mtmp++
                    WasmModuleBuilder.EmitLocalGet(Code, roundBit);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Eq);
                    WasmModuleBuilder.EmitLocalGet(Code, sticky);
                    WasmModuleBuilder.EmitLocalGet(Code, mtmp);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32And);
                    Code.Add(WasmOpCodes.I32Or);
                    Code.Add(WasmOpCodes.I32And);
                    Code.Add(WasmOpCodes.If);
                    Code.Add(WasmOpCodes.Void);
                    WasmModuleBuilder.EmitLocalGet(Code, mtmp);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Add);
                    WasmModuleBuilder.EmitLocalSet(Code, mtmp);
                    Code.Add(WasmOpCodes.End);
                    // result = sign | (mtmp & subMask)   (E4M3: 0x7F, E5M2: pack mant+exp-carry 0x7F too)
                    WasmModuleBuilder.EmitLocalGet(Code, sign);
                    WasmModuleBuilder.EmitLocalGet(Code, mtmp);
                    WasmModuleBuilder.EmitI32Const(Code, 0x7F);
                    Code.Add(WasmOpCodes.I32And);
                    Code.Add(WasmOpCodes.I32Or);
                    WasmModuleBuilder.EmitLocalSet(Code, result);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    WasmModuleBuilder.EmitLocalSet(Code, done);
                }
                Code.Add(WasmOpCodes.End);
            }
            Code.Add(WasmOpCodes.End);
            Code.Add(WasmOpCodes.End);

            // NORMAL range (if not done): round 23->mantBits (RNE).
            WasmModuleBuilder.EmitLocalGet(Code, done);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            {
                // mtmp = f32Mant >> dropBits  (top mantBits)
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, dropBits);
                Code.Add(WasmOpCodes.I32ShrU);
                WasmModuleBuilder.EmitLocalSet(Code, mtmp);
                // roundBit = (f32Mant >> (dropBits-1)) & 1
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, dropBits - 1);
                Code.Add(WasmOpCodes.I32ShrU);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32And);
                WasmModuleBuilder.EmitLocalSet(Code, roundBit);
                // sticky = (f32Mant & ((1<<(dropBits-1))-1)) != 0
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, (1 << (dropBits - 1)) - 1);
                Code.Add(WasmOpCodes.I32And);
                WasmModuleBuilder.EmitI32Const(Code, 0);
                Code.Add(WasmOpCodes.I32Ne);
                WasmModuleBuilder.EmitLocalSet(Code, sticky);
                // outBits = ((ev + bias) << mantBits) | mtmp  -> reuse signif
                WasmModuleBuilder.EmitLocalGet(Code, ev);
                WasmModuleBuilder.EmitI32Const(Code, bias);
                Code.Add(WasmOpCodes.I32Add);
                WasmModuleBuilder.EmitI32Const(Code, mantBits);
                Code.Add(WasmOpCodes.I32Shl);
                WasmModuleBuilder.EmitLocalGet(Code, mtmp);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, signif);
                // if roundBit==1 && (sticky || (mtmp&1)) -> outBits++
                WasmModuleBuilder.EmitLocalGet(Code, roundBit);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Eq);
                WasmModuleBuilder.EmitLocalGet(Code, sticky);
                WasmModuleBuilder.EmitLocalGet(Code, mtmp);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32And);
                Code.Add(WasmOpCodes.I32Or);
                Code.Add(WasmOpCodes.I32And);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, signif);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Add);
                WasmModuleBuilder.EmitLocalSet(Code, signif);
                Code.Add(WasmOpCodes.End);
                if (isE4M3)
                {
                    // E4M3 (fn): if signif (FULL, incl a 0x80 carry) reaches the 0x7F slot -> 0x7F (NaN).
                    // Compare the full value (not masked) so the round-up-past-448 carry is caught.
                    WasmModuleBuilder.EmitLocalGet(Code, signif);
                    WasmModuleBuilder.EmitI32Const(Code, 0x7F);
                    Code.Add(WasmOpCodes.I32GeU);
                    Code.Add(WasmOpCodes.If);
                    Code.Add(WasmOpCodes.Void);
                    WasmModuleBuilder.EmitI32Const(Code, 0x7F);   // fn: NaN
                    WasmModuleBuilder.EmitLocalSet(Code, signif);
                    Code.Add(WasmOpCodes.End);
                }
                // result = sign | (outBits & 0x7F)
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalGet(Code, signif);
                WasmModuleBuilder.EmitI32Const(Code, 0x7F);
                Code.Add(WasmOpCodes.I32And);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
            }
            Code.Add(WasmOpCodes.End);

            WasmModuleBuilder.EmitLocalGet(Code, result);
        }

        /// <summary>
        /// Emits inline Wasm to convert an FP4 E2M1 raw byte (i32, the 4-bit value in the low nibble on
        /// stack) to f32. E2M1FN: 1 sign / 2 exp / 1 mantissa, bias 1, 16 finite codes (NO Inf, NO NaN);
        /// magnitudes {0,.5,1,1.5,2,3,4,6}. Direct port of the OpenCL <c>_e2m1_bits_to_f32</c> helper /
        /// the managed <c>ConvertFloat4E2M1ToFloat</c> (CPU-verified bit-exact to ml_dtypes.float4_e2m1fn).
        /// The only subnormal is 0.5 (e==0, m==1) -> f32 exp 126; no loop needed.
        /// </summary>
        protected void EmitFP4ToF32()
        {
            var code = AllocateNewLocal(WasmOpCodes.I32);
            var sign = AllocateNewLocal(WasmOpCodes.I32);
            var expo = AllocateNewLocal(WasmOpCodes.I32);
            var mant = AllocateNewLocal(WasmOpCodes.I32);
            var result = AllocateNewLocal(WasmOpCodes.I32);

            // code = raw & 0x0F
            WasmModuleBuilder.EmitI32Const(Code, 0x0F);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, code);

            // sign = (code & 0x8) << 28   (E2M1 sign bit 3 -> f32 sign bit 31)
            WasmModuleBuilder.EmitLocalGet(Code, code);
            WasmModuleBuilder.EmitI32Const(Code, 0x8);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitI32Const(Code, 28);
            Code.Add(WasmOpCodes.I32Shl);
            WasmModuleBuilder.EmitLocalSet(Code, sign);

            // expo = (code >> 1) & 0x3
            WasmModuleBuilder.EmitLocalGet(Code, code);
            WasmModuleBuilder.EmitI32Const(Code, 1);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0x3);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, expo);

            // mant = code & 0x1
            WasmModuleBuilder.EmitLocalGet(Code, code);
            WasmModuleBuilder.EmitI32Const(Code, 0x1);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, mant);

            // Default = NORMAL: result = sign | ((expo - 1 + 127) << 23) | (mant << 22)
            WasmModuleBuilder.EmitLocalGet(Code, sign);
            WasmModuleBuilder.EmitLocalGet(Code, expo);
            WasmModuleBuilder.EmitI32Const(Code, 126); // -1 + 127
            Code.Add(WasmOpCodes.I32Add);
            WasmModuleBuilder.EmitI32Const(Code, 23);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalGet(Code, mant);
            WasmModuleBuilder.EmitI32Const(Code, 22);
            Code.Add(WasmOpCodes.I32Shl);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalSet(Code, result);

            // expo == 0 -> zero or subnormal (0.5)
            WasmModuleBuilder.EmitLocalGet(Code, expo);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            {
                // mant == 0 -> result = sign (+-0); else -> result = sign | (126 << 23) (= +-0.5)
                WasmModuleBuilder.EmitLocalGet(Code, mant);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                Code.Add(WasmOpCodes.Else);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitI32Const(Code, 126 << 23);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                Code.Add(WasmOpCodes.End);
            }
            Code.Add(WasmOpCodes.End);

            // f32.reinterpret(result)
            WasmModuleBuilder.EmitLocalGet(Code, result);
            Code.Add(WasmOpCodes.F32ReinterpretI32);
        }

        /// <summary>
        /// Emits inline Wasm to convert f32 (on stack) to an FP4 E2M1 raw byte (i32, 4-bit value in the
        /// low nibble). RNE rounding; finite overflow AND +-Inf saturate to +-6 (0x7 / 0xF); NaN -> -0
        /// (0x8). Direct port of the OpenCL <c>_f32_to_e2m1_bits</c> helper / the managed
        /// <c>ConvertFloatToFloat4E2M1</c> (CPU-verified bit-exact to ml_dtypes.float4_e2m1fn). The
        /// subnormal path is branchless; the shift is clamped (shift &gt; 31 -> +-0) like the reference.
        /// </summary>
        protected void EmitF32ToFP4()
        {
            var bits = AllocateNewLocal(WasmOpCodes.I32);
            var sign = AllocateNewLocal(WasmOpCodes.I32);
            var rest = AllocateNewLocal(WasmOpCodes.I32);
            var f32Exp = AllocateNewLocal(WasmOpCodes.I32);
            var f32Mant = AllocateNewLocal(WasmOpCodes.I32);
            var e = AllocateNewLocal(WasmOpCodes.I32);
            var result = AllocateNewLocal(WasmOpCodes.I32);
            var signif = AllocateNewLocal(WasmOpCodes.I32);
            var shift = AllocateNewLocal(WasmOpCodes.I32);
            var q = AllocateNewLocal(WasmOpCodes.I32);
            var roundBit = AllocateNewLocal(WasmOpCodes.I32);
            var sticky = AllocateNewLocal(WasmOpCodes.I32);
            var mant1 = AllocateNewLocal(WasmOpCodes.I32);
            var outBits = AllocateNewLocal(WasmOpCodes.I32);
            var done = AllocateNewLocal(WasmOpCodes.I32); // 1 once result is final

            Code.Add(WasmOpCodes.I32ReinterpretF32);
            WasmModuleBuilder.EmitLocalSet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 0);
            WasmModuleBuilder.EmitLocalSet(Code, done);

            // sign = (bits >> 28) & 0x8   (E2M1 sign bit 3)
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 28);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0x8);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, sign);

            // rest = bits & 0x7FFFFFFF
            WasmModuleBuilder.EmitLocalGet(Code, bits);
            WasmModuleBuilder.EmitI32Const(Code, 0x7FFFFFFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, rest);

            // NaN: rest > 0x7F800000 -> 0x8 (-0)
            WasmModuleBuilder.EmitLocalGet(Code, rest);
            WasmModuleBuilder.EmitI32Const(Code, 0x7F800000);
            Code.Add(WasmOpCodes.I32GtU);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitI32Const(Code, 0x8);
            WasmModuleBuilder.EmitLocalSet(Code, result);
            WasmModuleBuilder.EmitI32Const(Code, 1);
            WasmModuleBuilder.EmitLocalSet(Code, done);
            Code.Add(WasmOpCodes.End);

            // +-Inf: rest == 0x7F800000 -> sign | 0x7 (+-6)
            WasmModuleBuilder.EmitLocalGet(Code, done);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, rest);
            WasmModuleBuilder.EmitI32Const(Code, 0x7F800000);
            Code.Add(WasmOpCodes.I32Eq);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, sign);
            WasmModuleBuilder.EmitI32Const(Code, 0x7);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalSet(Code, result);
            WasmModuleBuilder.EmitI32Const(Code, 1);
            WasmModuleBuilder.EmitLocalSet(Code, done);
            Code.Add(WasmOpCodes.End);
            Code.Add(WasmOpCodes.End);

            // f32Exp = (rest >> 23) & 0xFF ; f32Mant = rest & 0x7FFFFF ; e = f32Exp - 127
            WasmModuleBuilder.EmitLocalGet(Code, rest);
            WasmModuleBuilder.EmitI32Const(Code, 23);
            Code.Add(WasmOpCodes.I32ShrU);
            WasmModuleBuilder.EmitI32Const(Code, 0xFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, f32Exp);
            WasmModuleBuilder.EmitLocalGet(Code, rest);
            WasmModuleBuilder.EmitI32Const(Code, 0x7FFFFF);
            Code.Add(WasmOpCodes.I32And);
            WasmModuleBuilder.EmitLocalSet(Code, f32Mant);
            WasmModuleBuilder.EmitLocalGet(Code, f32Exp);
            WasmModuleBuilder.EmitI32Const(Code, 127);
            Code.Add(WasmOpCodes.I32Sub);
            WasmModuleBuilder.EmitLocalSet(Code, e);

            // FINITE OVERFLOW: e > 2 -> sign | 0x7 (+-6)
            WasmModuleBuilder.EmitLocalGet(Code, done);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, e);
            WasmModuleBuilder.EmitI32Const(Code, 2);
            Code.Add(WasmOpCodes.I32GtS);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, sign);
            WasmModuleBuilder.EmitI32Const(Code, 0x7);
            Code.Add(WasmOpCodes.I32Or);
            WasmModuleBuilder.EmitLocalSet(Code, result);
            WasmModuleBuilder.EmitI32Const(Code, 1);
            WasmModuleBuilder.EmitLocalSet(Code, done);
            Code.Add(WasmOpCodes.End);
            Code.Add(WasmOpCodes.End);

            // UNDERFLOW / subnormal: e < 0
            WasmModuleBuilder.EmitLocalGet(Code, done);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            WasmModuleBuilder.EmitLocalGet(Code, e);
            WasmModuleBuilder.EmitI32Const(Code, 0);
            Code.Add(WasmOpCodes.I32LtS);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            {
                // f32Exp == 0 -> +-0 = sign  (f32 zero/subnormal)
                WasmModuleBuilder.EmitLocalGet(Code, f32Exp);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);

                // signif = f32Mant | 0x800000 ; shift = (-1 - e) + 23
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, 0x800000);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, signif);
                WasmModuleBuilder.EmitI32Const(Code, -1);
                WasmModuleBuilder.EmitLocalGet(Code, e);
                Code.Add(WasmOpCodes.I32Sub);
                WasmModuleBuilder.EmitI32Const(Code, 23);
                Code.Add(WasmOpCodes.I32Add);
                WasmModuleBuilder.EmitLocalSet(Code, shift);

                // shift > 31 -> +-0 (only if not already done)
                WasmModuleBuilder.EmitLocalGet(Code, done);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, shift);
                WasmModuleBuilder.EmitI32Const(Code, 31);
                Code.Add(WasmOpCodes.I32GtS);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalSet(Code, result);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                WasmModuleBuilder.EmitLocalSet(Code, done);
                Code.Add(WasmOpCodes.End);
                Code.Add(WasmOpCodes.End);

                // if still not done: q = signif >> shift; RNE; result = sign | (q & 0x7)
                WasmModuleBuilder.EmitLocalGet(Code, done);
                Code.Add(WasmOpCodes.I32Eqz);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                {
                    // q = signif >> shift
                    WasmModuleBuilder.EmitLocalGet(Code, signif);
                    WasmModuleBuilder.EmitLocalGet(Code, shift);
                    Code.Add(WasmOpCodes.I32ShrU);
                    WasmModuleBuilder.EmitLocalSet(Code, q);
                    // roundBit = (signif >> (shift-1)) & 1
                    WasmModuleBuilder.EmitLocalGet(Code, signif);
                    WasmModuleBuilder.EmitLocalGet(Code, shift);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Sub);
                    Code.Add(WasmOpCodes.I32ShrU);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32And);
                    WasmModuleBuilder.EmitLocalSet(Code, roundBit);
                    // sticky = (signif & ((1 << (shift-1)) - 1)) != 0
                    WasmModuleBuilder.EmitLocalGet(Code, signif);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    WasmModuleBuilder.EmitLocalGet(Code, shift);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Sub);
                    Code.Add(WasmOpCodes.I32Shl);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Sub);
                    Code.Add(WasmOpCodes.I32And);
                    WasmModuleBuilder.EmitI32Const(Code, 0);
                    Code.Add(WasmOpCodes.I32Ne);
                    WasmModuleBuilder.EmitLocalSet(Code, sticky);
                    // if roundBit==1 && (sticky != 0 || (q & 1)) -> q++
                    WasmModuleBuilder.EmitLocalGet(Code, roundBit);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Eq);
                    WasmModuleBuilder.EmitLocalGet(Code, sticky);
                    WasmModuleBuilder.EmitLocalGet(Code, q);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32And);
                    Code.Add(WasmOpCodes.I32Or);
                    Code.Add(WasmOpCodes.I32And);
                    Code.Add(WasmOpCodes.If);
                    Code.Add(WasmOpCodes.Void);
                    WasmModuleBuilder.EmitLocalGet(Code, q);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    Code.Add(WasmOpCodes.I32Add);
                    WasmModuleBuilder.EmitLocalSet(Code, q);
                    Code.Add(WasmOpCodes.End);
                    // result = sign | (q & 0x7)
                    WasmModuleBuilder.EmitLocalGet(Code, sign);
                    WasmModuleBuilder.EmitLocalGet(Code, q);
                    WasmModuleBuilder.EmitI32Const(Code, 0x7);
                    Code.Add(WasmOpCodes.I32And);
                    Code.Add(WasmOpCodes.I32Or);
                    WasmModuleBuilder.EmitLocalSet(Code, result);
                    WasmModuleBuilder.EmitI32Const(Code, 1);
                    WasmModuleBuilder.EmitLocalSet(Code, done);
                }
                Code.Add(WasmOpCodes.End);
            }
            Code.Add(WasmOpCodes.End);
            Code.Add(WasmOpCodes.End);

            // NORMAL range (e in 0..2, if not done): round mantissa 23 -> 1 bit (RNE).
            WasmModuleBuilder.EmitLocalGet(Code, done);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            {
                // mant1 = f32Mant >> 22  (top mantissa bit)
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, 22);
                Code.Add(WasmOpCodes.I32ShrU);
                WasmModuleBuilder.EmitLocalSet(Code, mant1);
                // roundBit = (f32Mant >> 21) & 1
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, 21);
                Code.Add(WasmOpCodes.I32ShrU);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32And);
                WasmModuleBuilder.EmitLocalSet(Code, roundBit);
                // sticky = (f32Mant & 0x1FFFFF) != 0
                WasmModuleBuilder.EmitLocalGet(Code, f32Mant);
                WasmModuleBuilder.EmitI32Const(Code, 0x1FFFFF);
                Code.Add(WasmOpCodes.I32And);
                WasmModuleBuilder.EmitI32Const(Code, 0);
                Code.Add(WasmOpCodes.I32Ne);
                WasmModuleBuilder.EmitLocalSet(Code, sticky);
                // outBits = ((e + 1) << 1) | mant1
                WasmModuleBuilder.EmitLocalGet(Code, e);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Add);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Shl);
                WasmModuleBuilder.EmitLocalGet(Code, mant1);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, outBits);
                // if roundBit==1 && (sticky != 0 || (mant1 & 1)) -> outBits++
                WasmModuleBuilder.EmitLocalGet(Code, roundBit);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Eq);
                WasmModuleBuilder.EmitLocalGet(Code, sticky);
                WasmModuleBuilder.EmitLocalGet(Code, mant1);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32And);
                Code.Add(WasmOpCodes.I32Or);
                Code.Add(WasmOpCodes.I32And);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, outBits);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Add);
                WasmModuleBuilder.EmitLocalSet(Code, outBits);
                Code.Add(WasmOpCodes.End);
                // carry past max magnitude (0x7 = 6) saturates to 6: if outBits > 0x7 -> outBits = 0x7
                WasmModuleBuilder.EmitLocalGet(Code, outBits);
                WasmModuleBuilder.EmitI32Const(Code, 0x7);
                Code.Add(WasmOpCodes.I32GtU);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitI32Const(Code, 0x7);
                WasmModuleBuilder.EmitLocalSet(Code, outBits);
                Code.Add(WasmOpCodes.End);
                // result = sign | (outBits & 0x7)
                WasmModuleBuilder.EmitLocalGet(Code, sign);
                WasmModuleBuilder.EmitLocalGet(Code, outBits);
                WasmModuleBuilder.EmitI32Const(Code, 0x7);
                Code.Add(WasmOpCodes.I32And);
                Code.Add(WasmOpCodes.I32Or);
                WasmModuleBuilder.EmitLocalSet(Code, result);
            }
            Code.Add(WasmOpCodes.End);

            WasmModuleBuilder.EmitLocalGet(Code, result);
        }

        /// <summary>
        /// f64 on the stack -> f32 rounded to odd (truncate toward zero, then set the lowest bit when inexact): a later
        /// rounding to fewer bits (fp16) then gives the correctly rounded result of the double, a single rounding.
        /// </summary>
        protected void EmitF64ToF32RoundToOdd()
        {
            var d = AllocateNewLocal(WasmOpCodes.F64);
            var f = AllocateNewLocal(WasmOpCodes.F32);
            var bits = AllocateNewLocal(WasmOpCodes.I32);
            WasmModuleBuilder.EmitLocalTee(Code, d);
            Code.Add(WasmOpCodes.F32DemoteF64);
            WasmModuleBuilder.EmitLocalSet(Code, f);
            // if (promote(f) != d && d == d)  [inexact, not NaN]
            WasmModuleBuilder.EmitLocalGet(Code, f);
            Code.Add(WasmOpCodes.F64PromoteF32);
            WasmModuleBuilder.EmitLocalGet(Code, d);
            Code.Add(WasmOpCodes.F64Ne);
            WasmModuleBuilder.EmitLocalGet(Code, d);
            WasmModuleBuilder.EmitLocalGet(Code, d);
            Code.Add(WasmOpCodes.F64Eq);
            Code.Add(WasmOpCodes.I32And);
            Code.Add(WasmOpCodes.If);
            Code.Add(WasmOpCodes.Void);
            {
                WasmModuleBuilder.EmitLocalGet(Code, f);
                Code.Add(WasmOpCodes.I32ReinterpretF32);
                WasmModuleBuilder.EmitLocalSet(Code, bits);
                // rounded away from zero (|promote(f)| > |d|): step the magnitude down one ulp (truncation)
                WasmModuleBuilder.EmitLocalGet(Code, f);
                Code.Add(WasmOpCodes.F64PromoteF32);
                Code.Add(WasmOpCodes.F64Abs);
                WasmModuleBuilder.EmitLocalGet(Code, d);
                Code.Add(WasmOpCodes.F64Abs);
                Code.Add(WasmOpCodes.F64Gt);
                Code.Add(WasmOpCodes.If);
                Code.Add(WasmOpCodes.Void);
                WasmModuleBuilder.EmitLocalGet(Code, bits);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Sub);
                WasmModuleBuilder.EmitLocalSet(Code, bits);
                Code.Add(WasmOpCodes.End);
                // sticky bit
                WasmModuleBuilder.EmitLocalGet(Code, bits);
                WasmModuleBuilder.EmitI32Const(Code, 1);
                Code.Add(WasmOpCodes.I32Or);
                Code.Add(WasmOpCodes.F32ReinterpretI32);
                WasmModuleBuilder.EmitLocalSet(Code, f);
            }
            Code.Add(WasmOpCodes.End);
            WasmModuleBuilder.EmitLocalGet(Code, f);
        }

        /// <summary>
        /// Emits a numeric conversion. Float-to-integer uses the saturating <c>trunc_sat</c> family
        /// (NaN becomes 0, out-of-range values clamp, matching .NET), signedness follows the IR
        /// convert flags, and narrowing to 8/16-bit integers sign-extends or masks the i32 result.
        /// </summary>
        /// <param name="value">The conversion.</param>
        public virtual void GenerateCode(ConvertValue value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            var src = value.Value.Resolve();
            var srcType = GetWasmTypeFromIR(src.Type);
            var dstType = GetWasmType(value);

            // Detect unsigned source conversion
            bool isSourceUnsigned = (value.Flags & ConvertFlags.SourceUnsigned) == ConvertFlags.SourceUnsigned;
            bool isTargetUnsigned = (value.Flags & ConvertFlags.TargetUnsigned) == ConvertFlags.TargetUnsigned;

            EmitGetLocal(src);

            // A sub-word source (Int8 / Int16, held in an i32) widened to i64 / f32 / f64 is first re-extended per
            // SourceUnsigned: the i32 may hold it sign-extended (a byte load the codegen could not tie to a byte
            // parameter - in a helper, or through a sub-view - is `i32.load8_s`), and i64.extend_i32_u of 0xFFFFFFA1 is
            // not 0xA1. `(ulong)buf[pos] << shift` in a bool decoder helper filled its 64-bit window with 0xFF bytes
            // (SpawnDev.Codecs VP8 keyframe decoder on Wasm, 2026-10-28). The i32 destination is re-extended below.
            if (dstType != WasmOpCodes.I32)
            {
                var subWordSource = src.BasicValueType;
                if (subWordSource == BasicValueType.Int8 || subWordSource == BasicValueType.Int16)
                {
                    if (isSourceUnsigned)
                    {
                        WasmModuleBuilder.EmitI32Const(Code, subWordSource == BasicValueType.Int8 ? 0xFF : 0xFFFF);
                        Code.Add(WasmOpCodes.I32And);
                    }
                    else
                        Code.Add(subWordSource == BasicValueType.Int8 ? WasmOpCodes.I32Extend8S : WasmOpCodes.I32Extend16S);
                }
            }

            // Float -> integer uses the SATURATING trunc_sat family (0xFC prefix): .NET 9+
            // conversions saturate (NaN -> 0, out of range -> MinValue/MaxValue), while the plain
            // trunc opcodes TRAP ("float unrepresentable in integer range") and killed the whole
            // dispatch. The unsigned variant is chosen by the TARGET's signedness - the plain
            // signed opcode trapped on an in-range (uint)2147483648.0.
            uint? truncSat = (srcType, dstType) switch
            {
                (WasmOpCodes.F32, WasmOpCodes.I32) => isTargetUnsigned ? 1u : 0u, // i32.trunc_sat_f32_s/u
                (WasmOpCodes.F64, WasmOpCodes.I32) => isTargetUnsigned ? 3u : 2u, // i32.trunc_sat_f64_s/u
                (WasmOpCodes.F32, WasmOpCodes.I64) => isTargetUnsigned ? 5u : 4u, // i64.trunc_sat_f32_s/u
                (WasmOpCodes.F64, WasmOpCodes.I64) => isTargetUnsigned ? 7u : 6u, // i64.trunc_sat_f64_s/u
                _ => null
            };
            if (truncSat.HasValue)
            {
                Code.Add(0xFC);
                WasmModuleBuilder.EmitU32Leb128(Code, truncSat.Value);
            }

            // A Half is held in an f32: a conversion INTO Half must round to fp16 itself (it was the plain f32 conversion,
            // and float -> Half -> float returned the input: 8,711 of 8,716 values; SpawnDev.ILGPU.ML's exact fp16 hi + lo
            // split, Tuvok 2026-11-14). EmitF32ToF16 / EmitF16ToF32 are IEEE round to nearest even. A double is first
            // demoted with round-to-odd, so the fp16 rounding after it is the single rounding .NET does.
            // bf16 / FP8 / FP4 (also held in an f32) had the same identity conversion (Tuvok, 2026-11-14).
            var lowp = value.BasicValueType;
            if (src.BasicValueType != lowp && (lowp == BasicValueType.Float16 || lowp == BasicValueType.BFloat16
                || lowp == BasicValueType.Float8E4M3 || lowp == BasicValueType.Float8E5M2 || lowp == BasicValueType.Float4E2M1))
            {
                if (srcType == WasmOpCodes.F64)
                    EmitF64ToF32RoundToOdd();
                else if (srcType == WasmOpCodes.I32)
                    Code.Add(isSourceUnsigned ? WasmOpCodes.F32ConvertI32U : WasmOpCodes.F32ConvertI32S);
                else if (srcType == WasmOpCodes.I64)
                    Code.Add(isSourceUnsigned ? WasmOpCodes.F32ConvertI64U : WasmOpCodes.F32ConvertI64S);
                switch (lowp)
                {
                    case BasicValueType.Float16: EmitF32ToF16(); EmitF16ToF32(); break;
                    case BasicValueType.BFloat16: EmitF32ToBF16(); EmitBF16ToF32(); break;
                    case BasicValueType.Float4E2M1: EmitF32ToFP4(); EmitFP4ToF32(); break;
                    default:
                        bool isE4M3 = lowp == BasicValueType.Float8E4M3;
                        EmitF32ToFP8(isE4M3);
                        EmitFP8ToF32(isE4M3);
                        break;
                }
                WasmModuleBuilder.EmitLocalSet(Code, target);
                return;
            }

            byte? opcode = truncSat.HasValue ? null : (srcType, dstType, isSourceUnsigned) switch
            {
                (WasmOpCodes.I32, WasmOpCodes.I64, false) => WasmOpCodes.I64ExtendI32S,
                (WasmOpCodes.I32, WasmOpCodes.I64, true) => WasmOpCodes.I64ExtendI32U,
                (WasmOpCodes.I32, WasmOpCodes.F32, false) => WasmOpCodes.F32ConvertI32S,
                (WasmOpCodes.I32, WasmOpCodes.F32, true) => WasmOpCodes.F32ConvertI32U,
                (WasmOpCodes.I32, WasmOpCodes.F64, false) => WasmOpCodes.F64ConvertI32S,
                (WasmOpCodes.I32, WasmOpCodes.F64, true) => WasmOpCodes.F64ConvertI32U,
                (WasmOpCodes.I64, WasmOpCodes.I32, _) => WasmOpCodes.I32WrapI64,
                // A ulong source must use the unsigned convert: the signed one read
                // ulong.MaxValue as -1.
                (WasmOpCodes.I64, WasmOpCodes.F32, false) => WasmOpCodes.F32ConvertI64S,
                (WasmOpCodes.I64, WasmOpCodes.F32, true) => WasmOpCodes.F32ConvertI64U,
                (WasmOpCodes.I64, WasmOpCodes.F64, false) => WasmOpCodes.F64ConvertI64S,
                (WasmOpCodes.I64, WasmOpCodes.F64, true) => WasmOpCodes.F64ConvertI64U,
                (WasmOpCodes.F32, WasmOpCodes.F64, _) => WasmOpCodes.F64PromoteF32,
                (WasmOpCodes.F64, WasmOpCodes.F32, _) => WasmOpCodes.F32DemoteF64,
                _ => null
            };

            if (opcode.HasValue)
                Code.Add(opcode.Value);

            // Sub-word narrowing: ILGPU IR types Int8 / Int16 / UInt8 / UInt16 all
            // lower to Wasm i32 (no native sub-word integer types in Wasm), so the
            // (srcWasm, dstWasm) switch above sees no narrowing case for them.
            // Apply truncation explicitly here so e.g. `(short)0x18000` doesn't
            // leave a 32-bit value on the stack with the high bits intact and
            // pollute downstream stages of the iDCT 16x16 butterfly (Bug 2 from
            // tuvok-to-geordi-idct16x16-two-bugs-2026-04-25.md). Same fix covers
            // (sbyte) / (byte) / (ushort).
            //
            // i32.extend16_s / i32.extend8_s sign-extend from bit 15 / bit 7.
            // For unsigned target, mask with 0xFFFF / 0xFF to zero-extend.
            // F32 / F64 / I64 destinations skip this (their wasm dst type isn't
            // I32 here, so the narrowing branch doesn't apply).
            if (dstType == WasmOpCodes.I32)
            {
                var dstBasicType = value.Type.BasicValueType;
                if (dstBasicType == BasicValueType.Int16)
                {
                    if (isTargetUnsigned)
                    {
                        WasmModuleBuilder.EmitI32Const(Code, 0xFFFF);
                        Code.Add(WasmOpCodes.I32And);
                    }
                    else
                    {
                        Code.Add(WasmOpCodes.I32Extend16S);
                    }
                }
                else if (dstBasicType == BasicValueType.Int8)
                {
                    if (isTargetUnsigned)
                    {
                        WasmModuleBuilder.EmitI32Const(Code, 0xFF);
                        Code.Add(WasmOpCodes.I32And);
                    }
                    else
                    {
                        Code.Add(WasmOpCodes.I32Extend8S);
                    }
                }
                else
                {
                    // Widening from a SUB-WORD source (Int16/Int8) to a wider int (Int32). The
                    // (srcWasm=i32, dstWasm=i32) switch above emits no opcode, so the source value
                    // passes through unchanged - but it may be zero-extended (unsigned sub-word
                    // load, or a `(short)`/`(sbyte)` reinterpret the core IR elides since short and
                    // ushort share BasicValueType.Int16). Re-extend the low bits per SourceUnsigned
                    // so the high bits are correct: PopArithmeticArgs promotes the `(short)` operand
                    // of `(short)Interop.FloatAsInt(half) >> 15` (AscendingHalf's ones-complement
                    // mask) to i32 via THIS convert before the shift; without the re-extension the
                    // `>> 15` saw a zero-extended value and returned 0 instead of 0xFFFF for
                    // negative Halves. Idempotent for already-extended values; desktop backends use
                    // native sub-word registers and never reach this codegen.
                    var srcBasicType = value.Value.BasicValueType;
                    if (srcBasicType == BasicValueType.Int16)
                    {
                        if (isSourceUnsigned)
                        {
                            WasmModuleBuilder.EmitI32Const(Code, 0xFFFF);
                            Code.Add(WasmOpCodes.I32And);
                        }
                        else
                        {
                            Code.Add(WasmOpCodes.I32Extend16S);
                        }
                    }
                    else if (srcBasicType == BasicValueType.Int8)
                    {
                        if (isSourceUnsigned)
                        {
                            WasmModuleBuilder.EmitI32Const(Code, 0xFF);
                            Code.Add(WasmOpCodes.I32And);
                        }
                        else
                        {
                            Code.Add(WasmOpCodes.I32Extend8S);
                        }
                    }
                }
            }

            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        // Casts
        /// <summary>Converts an integer to an i32 pointer, wrapping an i64 source with <c>i32.wrap_i64</c>.</summary>
        /// <param name="cast">The int-to-pointer cast.</param>
        public virtual void GenerateCode(IntAsPointerCast cast)
        {
            // Pointers in Wasm are always i32
            var target = AllocateLocal(cast);
            var src = cast.Value.Resolve();
            EmitGetLocal(src);
            // If source int is i64, wrap to i32 for pointer
            if (GetWasmTypeFromIR(src.Type) == WasmOpCodes.I64)
                Code.Add(WasmOpCodes.I32WrapI64);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Converts an i32 pointer to an integer, sign-extending with <c>i64.extend_i32_s</c> for an i64 target.</summary>
        /// <param name="cast">The pointer-to-int cast.</param>
        public virtual void GenerateCode(PointerAsIntCast cast)
        {
            // Source pointer is i32, target int may be i32 or i64
            var dstType = GetWasmType(cast);
            var target = AllocateLocal(cast, dstType);
            EmitGetLocal(cast.Value.Resolve());
            // If target int is i64, extend from i32 pointer
            if (dstType == WasmOpCodes.I64)
                Code.Add(WasmOpCodes.I64ExtendI32S);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Copies the pointer unchanged; pointers are untyped i32 addresses in linear memory.</summary>
        /// <param name="cast">The pointer cast.</param>
        public virtual void GenerateCode(PointerCast cast)
        {
            var target = AllocateLocal(cast);
            EmitGetLocal(cast.Value.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Copies the pointer unchanged; all address spaces share the one linear memory.</summary>
        /// <param name="value">The address space cast.</param>
        public virtual void GenerateCode(AddressSpaceCast value)
        {
            var target = AllocateLocal(value);
            EmitGetLocal(value.Value.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// A view of one element type as another (<c>ArrayView.Cast</c>): the same base address, since a view is its base
        /// address in the flat Wasm memory model and an element address takes its element size from its own (the cast)
        /// type. This node was missing from the dispatcher, which skips an unknown node (logging it only under verbose
        /// logging): the cast's local stayed 0 and every access through it read or wrote linear-memory address 0. A
        /// shared float array read through <c>Cast&lt;F4&gt;()</c> read the bytes at address 0 (VecShared tests, 5.4.59 gate).
        /// </summary>
        /// <param name="value">The view cast.</param>
        public virtual void GenerateCode(ViewCast value)
        {
            var target = AllocateLocal(value);
            EmitGetLocal(value.Value.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>The byte size of one element of type <paramref name="elementType"/> (4 when it has no known size).</summary>
        protected static int ElementByteSize(TypeNode elementType) => elementType switch
        {
            PrimitiveType pt => GetElementSize(pt.BasicValueType),
            StructureType st => st.Size,
            _ => 4,
        };

        /// <summary>Reinterprets float bits as an integer (<c>i32.reinterpret_f32</c> / <c>i64.reinterpret_f64</c>).</summary>
        /// <param name="value">The float-as-int cast.</param>
        public virtual void GenerateCode(FloatAsIntCast value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            EmitGetLocal(value.Value.Resolve());
            var srcType = GetWasmTypeFromIR(value.Value.Resolve().Type);
            if (srcType == WasmOpCodes.F32) Code.Add(WasmOpCodes.I32ReinterpretF32);
            else if (srcType == WasmOpCodes.F64) Code.Add(WasmOpCodes.I64ReinterpretF64);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Reinterprets integer bits as a float (<c>f32.reinterpret_i32</c> / <c>f64.reinterpret_i64</c>).</summary>
        /// <param name="value">The int-as-float cast.</param>
        public virtual void GenerateCode(IntAsFloatCast value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            EmitGetLocal(value.Value.Resolve());
            var srcType = GetWasmTypeFromIR(value.Value.Resolve().Type);
            if (srcType == WasmOpCodes.I32) Code.Add(WasmOpCodes.F32ReinterpretI32);
            else if (srcType == WasmOpCodes.I64) Code.Add(WasmOpCodes.F64ReinterpretI64);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        // Predicate
        /// <summary>
        /// Emits a <c>select</c> for <c>condition ? trueValue : falseValue</c>, first coercing both
        /// branch values to the predicate's Wasm type when their widths differ.
        /// </summary>
        /// <param name="predicate">The predicate.</param>
        public virtual void GenerateCode(Predicate predicate)
        {
            var wasmType = GetWasmType(predicate);
            var target = AllocateLocal(predicate, wasmType);
            var condition = predicate.Condition.Resolve();
            var trueVal = predicate.TrueValue.Resolve();
            var falseVal = predicate.FalseValue.Resolve();

            // The Wasm `select` instruction requires BOTH value operands to have the same
            // type, and the result must match the target local's type. The IR does not always
            // pre-convert the two branches to a common type — e.g. `cond ? 0 : longView[i]`
            // leaves an i32 constant against an i64 load — so emit a width/kind coercion to the
            // predicate's unified type for each branch. Without this, the validator rejects the
            // module ("local.set expected type i32, found i64" / select type mismatch). The
            // condition operand stays i32 (it is the boolean selector).
            EmitGetLocalCoercedTo(trueVal, wasmType);
            EmitGetLocalCoercedTo(falseVal, wasmType);
            EmitGetLocal(condition);
            Code.Add(WasmOpCodes.Select);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Emits a <c>local.get</c> for <paramref name="operand"/> and, if its Wasm type
        /// differs from <paramref name="targetType"/>, the numeric conversion that coerces it
        /// to that type (i32&lt;-&gt;i64 width, f32&lt;-&gt;f64 width). Used where the Wasm
        /// instruction requires operands of a single unified type (e.g. <c>select</c>) but the
        /// IR left mixed-width branches. Integer widening uses signed extension (the codegen
        /// default; matches <see cref="GenerateCode(ConvertValue)"/>).
        /// </summary>
        private void EmitGetLocalCoercedTo(Value operand, byte targetType)
        {
            EmitGetLocal(operand);
            var srcType = GetWasmType(operand);
            if (srcType == targetType)
                return;
            byte? conv = (srcType, targetType) switch
            {
                (WasmOpCodes.I32, WasmOpCodes.I64) => WasmOpCodes.I64ExtendI32S,
                (WasmOpCodes.I64, WasmOpCodes.I32) => WasmOpCodes.I32WrapI64,
                (WasmOpCodes.F32, WasmOpCodes.F64) => WasmOpCodes.F64PromoteF32,
                (WasmOpCodes.F64, WasmOpCodes.F32) => WasmOpCodes.F32DemoteF64,
                _ => (byte?)null,
            };
            if (conv.HasValue)
                Code.Add(conv.Value);
        }

        // Constants & Values
        /// <summary>
        /// Stores a constant. Half, BFloat16, FP8 and FP4 constants are converted to their f32 value,
        /// and QInt4 constants are stored sign-extended.
        /// </summary>
        /// <param name="value">The primitive constant.</param>
        public virtual void GenerateCode(PrimitiveValue value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            var wasmType = GetWasmType(value);

            switch (wasmType)
            {
                case WasmOpCodes.I32:
                    // QInt4 stores the raw nibble in rawValue; the i32 register holds the SIGN-EXTENDED
                    // value, so emit (int)QInt4Value (Int32Value would emit the raw 0..15 nibble - wrong
                    // for negatives, e.g. -8 stored as 8).
                    WasmModuleBuilder.EmitI32Const(Code,
                        value.BasicValueType == BasicValueType.QInt4
                            ? (int)value.QInt4Value
                            : value.Int32Value);
                    break;
                case WasmOpCodes.I64:
                    WasmModuleBuilder.EmitI64Const(Code, value.Int64Value);
                    break;
                case WasmOpCodes.F32:
                    // Float16/BFloat16 constants store raw 16-bit bits in rawValue — Float32Value
                    // reinterprets those bits as float (garbage). Promote via Float16Value/BFloat16Value.
                    float f32Const = value.BasicValueType == BasicValueType.Float16
                        ? (float)value.Float16Value
                        : value.BasicValueType == BasicValueType.BFloat16
                        ? (float)value.BFloat16Value
                        : value.BasicValueType == BasicValueType.Float8E4M3
                        ? (float)value.Float8E4M3Value
                        : value.BasicValueType == BasicValueType.Float8E5M2
                        ? (float)value.Float8E5M2Value
                        : value.BasicValueType == BasicValueType.Float4E2M1
                        ? (float)value.Float4E2M1Value
                        : value.Float32Value;
                    WasmModuleBuilder.EmitF32Const(Code, f32Const);
                    break;
                case WasmOpCodes.F64:
                    WasmModuleBuilder.EmitF64Const(Code, value.Float64Value);
                    break;
            }

            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Emits nothing; string values are not used in compute kernels.</summary>
        /// <param name="value">The string value.</param>
        public virtual void GenerateCode(StringValue value)
        {
            // Strings are not used in compute kernels — no-op
        }

        /// <summary>Stores the zero value of the null value's Wasm type (i32, i64, f32 or f64).</summary>
        /// <param name="value">The null value.</param>
        public virtual void GenerateCode(NullValue value)
        {
            var wasmType = GetWasmType(value);
            var target = AllocateLocal(value, wasmType);
            if (wasmType == WasmOpCodes.I64)
                WasmModuleBuilder.EmitI64Const(Code, 0);
            else if (wasmType == WasmOpCodes.F32)
                WasmModuleBuilder.EmitF32Const(Code, 0);
            else if (wasmType == WasmOpCodes.F64)
                WasmModuleBuilder.EmitF64Const(Code, 0);
            else
                WasmModuleBuilder.EmitI32Const(Code, 0);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Emits nothing; parameters are bound to locals by the kernel function generator.</summary>
        /// <param name="value">The parameter.</param>
        public virtual void GenerateCode(Parameter value)
        {
            // Parameters are handled by the kernel function generator
        }

        /// <summary>Allocates the phi's local; the incoming values are assigned at the branch sites.</summary>
        /// <param name="value">The phi value.</param>
        public virtual void GenerateCode(PhiValue value)
        {
            AllocateLocal(value, GetWasmType(value));
        }

        // Memory
        /// <summary>
        /// Base handler: copies the source local into the result local (no memory read). The kernel
        /// generator overrides this with typed memory loads.
        /// </summary>
        /// <param name="value">The load.</param>
        public virtual void GenerateCode(Load value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            EmitGetLocal(value.Source.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Base handler: emits nothing. The kernel generator overrides this with typed memory stores.</summary>
        /// <param name="value">The store.</param>
        public virtual void GenerateCode(Store value) { }

        /// <summary>
        /// Base handler: sets the allocation address to 0. The kernel generator overrides this to
        /// place local allocations in per-thread scratch and shared allocations in shared memory.
        /// </summary>
        /// <param name="value">The allocation.</param>
        public virtual void GenerateCode(Alloca value)
        {
            var target = AllocateLocal(value);
            WasmModuleBuilder.EmitI32Const(Code, 0);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Base handler: emits nothing. The kernel generator overrides this with an <c>atomic.fence</c>.</summary>
        /// <param name="barrier">The memory barrier.</param>
        public virtual void GenerateCode(MemoryBarrier barrier) { }

        /// <summary>
        /// Computes an element address as <c>source + offset * elementSize</c> in i32 arithmetic.
        /// The element size comes from the pointer's element type (4 bytes when unknown).
        /// </summary>
        /// <param name="value">The load-element-address value.</param>
        public virtual void GenerateCode(LoadElementAddress value)
        {
            var target = AllocateLocal(value);
            EmitGetLocal(value.Source.Resolve());
            EmitGetLocal(value.Offset.Resolve());
            int elemSize = 4;
            if (value.Type is AddressSpaceType addrType)
            {
                if (addrType.ElementType is PrimitiveType pt)
                    elemSize = GetElementSize(pt.BasicValueType);
                else if (addrType.ElementType is StructureType st)
                    elemSize = st.Size;
            }
            WasmModuleBuilder.EmitI32Const(Code, elemSize);
            Code.Add(WasmOpCodes.I32Mul);
            Code.Add(WasmOpCodes.I32Add);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// A sub-view's base address: <c>source + offset * elementSize</c> (a view is its base address
        /// in the flat Wasm memory model). The dispatcher used to skip this node, leaving the
        /// sub-view's local at 0 so everything through it read/wrote linear-memory address 0.
        /// </summary>
        /// <param name="value">The sub-view value.</param>
        public virtual void GenerateCode(SubViewValue value)
        {
            var target = AllocateLocal(value);
            EmitGetLocal(value.Source.Resolve());
            EmitGetLocal(value.Offset.Resolve());
            int elemSize = 4;
            if (value.Type is AddressSpaceType addrType)
            {
                if (addrType.ElementType is PrimitiveType pt)
                    elemSize = GetElementSize(pt.BasicValueType);
                else if (addrType.ElementType is StructureType st)
                    elemSize = st.Size;
            }
            WasmModuleBuilder.EmitI32Const(Code, elemSize);
            Code.Add(WasmOpCodes.I32Mul);
            Code.Add(WasmOpCodes.I32Add);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Computes a field address as the source address plus the field's byte offset within the
        /// structure. If the structure type cannot be resolved, the source address is used unchanged.
        /// </summary>
        /// <param name="value">The load-field-address value.</param>
        public virtual void GenerateCode(LoadFieldAddress value)
        {
            var target = AllocateLocal(value);
            EmitGetLocal(value.Source.Resolve());

            // Compute the byte offset for this field within the struct
            int fieldIndex = (int)value.FieldSpan.Index;
            try
            {
                var structType = value.StructureType;
                if (fieldIndex < structType.NumFields)
                {
                    int byteOffset = structType.GetOffset(new global::ILGPU.IR.Values.FieldAccess(fieldIndex));
                    if (byteOffset > 0)
                    {
                        WasmModuleBuilder.EmitI32Const(Code, byteOffset);
                        Code.Add(WasmOpCodes.I32Add);
                    }
                }
            }
            catch
            {
                // If we can't resolve the struct type, fall through with no offset
                if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Warning: Could not resolve struct type for LoadFieldAddress field {fieldIndex}");
            }

            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>Refuses the kernel: a view has another address in the module's memory in every launch.</summary>
        /// <param name="value">The align-to value.</param>
        /// <exception cref="UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(AlignTo value) =>
            throw UnsupportedKernelFeatureException.AlignTo(global::ILGPU.Runtime.AcceleratorType.Wasm);

        /// <summary>Copies the source pointer unchanged (an alignment hint only).</summary>
        /// <param name="value">The as-aligned value.</param>
        public virtual void GenerateCode(AsAligned value)
        {
            var target = AllocateLocal(value);
            EmitGetLocal(value.Source.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        // Structs/Fields
        /// <summary>
        /// Base handler: the structure's local receives its first field (or 0 when it has no
        /// fields). The kernel generator overrides this with a full struct materialization.
        /// </summary>
        /// <param name="value">The structure value.</param>
        public virtual void GenerateCode(StructureValue value)
        {
            var target = AllocateLocal(value);
            if (value.Count > 0)
                EmitGetLocal(value[0].Resolve());
            else
                WasmModuleBuilder.EmitI32Const(Code, 0);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Base handler: copies the object value's local into the result local. The kernel
        /// generator overrides this with real field access.
        /// </summary>
        /// <param name="value">The get-field value.</param>
        public virtual void GenerateCode(GetField value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            var source = value.ObjectValue.Resolve();
            EmitGetLocal(source);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Base handler: copies the new field value's local into the result local. The kernel
        /// generator overrides this with real field updates.
        /// </summary>
        /// <param name="value">The set-field value.</param>
        public virtual void GenerateCode(SetField value)
        {
            var target = AllocateLocal(value, GetWasmType(value));
            EmitGetLocal(value.Value.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        // Device Constants
        /// <summary>Base handler: allocates a local only. The kernel generator overrides this to compute the value.</summary>
        /// <param name="value">The grid index value.</param>
        public virtual void GenerateCode(GridIndexValue value) { AllocateLocal(value); }
        /// <summary>Base handler: allocates a local only. The kernel generator overrides this to compute the value.</summary>
        /// <param name="value">The group index value.</param>
        public virtual void GenerateCode(GroupIndexValue value) { AllocateLocal(value); }
        /// <summary>Base handler: allocates a local only. The kernel generator overrides this to compute the value.</summary>
        /// <param name="value">The grid dimension value.</param>
        public virtual void GenerateCode(GridDimensionValue value) { AllocateLocal(value); }
        /// <summary>Base handler: allocates a local only. The kernel generator overrides this to compute the value.</summary>
        /// <param name="value">The group dimension value.</param>
        public virtual void GenerateCode(GroupDimensionValue value) { AllocateLocal(value); }
        /// <summary>
        /// Base handler: stores 1. The kernel generator overrides this with
        /// <see cref="WasmBackend.WasmWarpSize"/>.
        /// </summary>
        /// <param name="value">The warp size value.</param>
        public virtual void GenerateCode(WarpSizeValue value)
        {
            var target = AllocateLocal(value);
            WasmModuleBuilder.EmitI32Const(Code, 1); // Wasm: no warp
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }
        /// <summary>
        /// Base handler: stores 0. The kernel generator overrides this with the emulated lane index.
        /// </summary>
        /// <param name="value">The lane index value.</param>
        public virtual void GenerateCode(LaneIdxValue value)
        {
            var target = AllocateLocal(value);
            WasmModuleBuilder.EmitI32Const(Code, 0); // Wasm: lane 0
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }
        /// <summary>
        /// Base handler: stores 0. The kernel generator overrides this with the dispatched dynamic
        /// shared memory length.
        /// </summary>
        /// <param name="value">The dynamic memory length value.</param>
        public virtual void GenerateCode(DynamicMemoryLengthValue value)
        {
            var target = AllocateLocal(value);
            WasmModuleBuilder.EmitI32Const(Code, 0);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Default GetViewLength handler: emits 0. Overridden in WasmKernelFunctionGenerator
        /// to read the actual length local that was passed at dispatch time.
        /// </summary>
        public virtual void GenerateCode(GetViewLength value)
        {
            var target = AllocateLocal(value, WasmOpCodes.I32);
            WasmModuleBuilder.EmitI32Const(Code, 0);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        // Views
        /// <summary>
        /// Generates code for a NewView IR node.
        /// NewView wraps a pointer + length into an ArrayView.
        /// In our flat Wasm memory model, the view IS the pointer.
        /// </summary>
        public virtual void GenerateCode(NewView value)
        {
            var target = AllocateLocal(value);
            // NewView.Pointer is the source pointer (e.g., from Alloca for shared memory)
            var pointer = value.Pointer.Resolve();
            EmitGetLocal(pointer);
            WasmModuleBuilder.EmitLocalSet(Code, target);
            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-NewView] target=local_{target} <- pointer=local_{GetLocal(pointer)} (IR={pointer.GetType().Name} id={pointer.Id})");
        }

        // Barriers & Atomics
        /// <summary>Emits nothing; predicate barriers are not lowered by the Wasm code generators.</summary>
        /// <param name="barrier">The predicate barrier.</param>
        public virtual void GenerateCode(PredicateBarrier barrier) { }
        /// <summary>Base handler: emits nothing. The kernel generator handles barriers.</summary>
        /// <param name="barrier">The barrier.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.Barrier barrier) { }
        /// <summary>Base handler: copies the broadcast variable into the result local (no cross-thread exchange).</summary>
        /// <param name="broadcast">The broadcast value.</param>
        public virtual void GenerateCode(Broadcast broadcast)
        {
            var target = AllocateLocal(broadcast, GetWasmType(broadcast));
            EmitGetLocal(broadcast.Variable.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }
        /// <summary>
        /// Base handler: copies the shuffled variable into the result local (no cross-lane exchange).
        /// The kernel generator overrides this with a shared-memory exchange.
        /// </summary>
        /// <param name="shuffle">The warp shuffle.</param>
        public virtual void GenerateCode(WarpShuffle shuffle)
        {
            var target = AllocateLocal(shuffle, GetWasmType(shuffle));
            EmitGetLocal(shuffle.Variable.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }
        /// <summary>
        /// Base handler: copies the shuffled variable into the result local (no cross-lane exchange).
        /// The kernel generator overrides this with a shared-memory exchange.
        /// </summary>
        /// <param name="shuffle">The sub-warp shuffle.</param>
        public virtual void GenerateCode(SubWarpShuffle shuffle)
        {
            var target = AllocateLocal(shuffle, GetWasmType(shuffle));
            EmitGetLocal(shuffle.Variable.Resolve());
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }
        /// <summary>
        /// Emits an atomic read-modify-write. Integer Add/And/Or/Xor/Exchange use the native
        /// <c>atomic.rmw</c> instructions, integer Min/Max and all float operations use a
        /// compare-exchange loop. The result is the value previously stored at the target.
        /// </summary>
        /// <param name="atomic">The atomic operation.</param>
        /// <exception cref="NotSupportedException">The atomic kind is not supported for the value type.</exception>
        public virtual void GenerateCode(GenericAtomic atomic)
        {
            // Thread-safe atomic RMW using Wasm threads proposal
            var target = AllocateLocal(atomic, GetWasmType(atomic));
            var address = atomic.Target.Resolve();
            var val = atomic.Value.Resolve();
            var wasmType = GetWasmType(atomic);

            // Float atomics: use CAS loop with reinterpret
            if (wasmType == WasmOpCodes.F32 || wasmType == WasmOpCodes.F64)
            {
                EmitFloatAtomicViaCAS(atomic, target, address, val, wasmType);
                return;
            }

            // For Add/Sub/And/Or/Xor/Exchange: use Wasm atomic RMW instructions
            // These return the OLD value atomically
            byte? atomicOpcode = (wasmType, atomic.Kind) switch
            {
                (WasmOpCodes.I32, AtomicKind.Add) => WasmOpCodes.I32AtomicRmwAdd,
                (WasmOpCodes.I32, AtomicKind.And) => WasmOpCodes.I32AtomicRmwAnd,
                (WasmOpCodes.I32, AtomicKind.Or) => WasmOpCodes.I32AtomicRmwOr,
                (WasmOpCodes.I32, AtomicKind.Xor) => WasmOpCodes.I32AtomicRmwXor,
                (WasmOpCodes.I32, AtomicKind.Exchange) => WasmOpCodes.I32AtomicRmwXchg,
                (WasmOpCodes.I64, AtomicKind.Add) => WasmOpCodes.I64AtomicRmwAdd,
                (WasmOpCodes.I64, AtomicKind.And) => WasmOpCodes.I64AtomicRmwAnd,
                (WasmOpCodes.I64, AtomicKind.Or) => WasmOpCodes.I64AtomicRmwOr,
                (WasmOpCodes.I64, AtomicKind.Xor) => WasmOpCodes.I64AtomicRmwXor,
                (WasmOpCodes.I64, AtomicKind.Exchange) => WasmOpCodes.I64AtomicRmwXchg,
                _ => null
            };

            if (atomicOpcode.HasValue)
            {
                // Atomic RMW: stack [addr, val] -> old_value
                uint align = wasmType == WasmOpCodes.I64 ? 3u : 2u;
                EmitGetLocal(address);
                EmitGetLocal(val);
                WasmModuleBuilder.EmitAtomicRmw(Code, atomicOpcode.Value, align, 0);
                WasmModuleBuilder.EmitLocalSet(Code, target);
                return;
            }


            // Min/Max: CAS loop (no native Wasm instruction)
            if (atomic.Kind == AtomicKind.Min || atomic.Kind == AtomicKind.Max)
            {
                EmitIntAtomicMinMax(atomic, target, address, val, wasmType);
                return;
            }

            // No silent fallback - throw for unhandled atomic kinds
            throw new NotSupportedException($"Unsupported atomic kind: {atomic.Kind} for Wasm type 0x{wasmType:X2}");
        }

        /// <summary>
        /// Emits an atomic Min/Max via CAS loop for integer types.
        /// Loop: old = atomic.load(addr); new = select(old, val, cmp); if cmpxchg(addr, old, new) == old, break
        /// </summary>
        private void EmitIntAtomicMinMax(GenericAtomic atomic, uint target, Value address, Value val, byte wasmType)
        {
            uint align = wasmType == WasmOpCodes.I64 ? 3u : 2u;
            byte loadOp = wasmType == WasmOpCodes.I64 ? WasmOpCodes.I64AtomicLoad : WasmOpCodes.I32AtomicLoad;
            byte cmpxchgOp = wasmType == WasmOpCodes.I64 ? WasmOpCodes.I64AtomicRmwCmpxchg : WasmOpCodes.I32AtomicRmwCmpxchg;
            byte eqOp = wasmType == WasmOpCodes.I64 ? WasmOpCodes.I64Eq : WasmOpCodes.I32Eq;
            bool isUnsigned = atomic.IsUnsigned;
            byte cmpOp = (atomic.Kind, wasmType, isUnsigned) switch
            {
                (AtomicKind.Min, WasmOpCodes.I32, false) => WasmOpCodes.I32LtS,
                (AtomicKind.Min, WasmOpCodes.I32, true) => WasmOpCodes.I32LtU,
                (AtomicKind.Min, WasmOpCodes.I64, false) => WasmOpCodes.I64LtS,
                (AtomicKind.Min, WasmOpCodes.I64, true) => WasmOpCodes.I64LtU,
                (AtomicKind.Max, WasmOpCodes.I32, false) => WasmOpCodes.I32GtS,
                (AtomicKind.Max, WasmOpCodes.I32, true) => WasmOpCodes.I32GtU,
                (AtomicKind.Max, WasmOpCodes.I64, false) => WasmOpCodes.I64GtS,
                (AtomicKind.Max, WasmOpCodes.I64, true) => WasmOpCodes.I64GtU,
                _ => throw new NotSupportedException($"Unsupported atomic Min/Max kind/type/unsigned combination: {atomic.Kind}/{wasmType}/{isUnsigned}")
            };

            var newVal = AllocateNewLocal(wasmType);
            var casResult = AllocateNewLocal(wasmType);

            // loop $cas_loop
            Code.Add(WasmOpCodes.Loop);
            Code.Add(WasmOpCodes.Void);

            // old = atomic.load(addr)
            EmitGetLocal(address);
            WasmModuleBuilder.EmitAtomicRmw(Code, loadOp, align, 0);
            WasmModuleBuilder.EmitLocalSet(Code, target);

            // new = select(old, val, old < val) for Min / select(old, val, old > val) for Max
            WasmModuleBuilder.EmitLocalGet(Code, target);
            EmitGetLocal(val);
            WasmModuleBuilder.EmitLocalGet(Code, target);
            EmitGetLocal(val);
            Code.Add(cmpOp);
            Code.Add(WasmOpCodes.Select);
            WasmModuleBuilder.EmitLocalSet(Code, newVal);

            // casResult = cmpxchg(addr, old, new) -> returns old value from memory
            EmitGetLocal(address);
            WasmModuleBuilder.EmitLocalGet(Code, target);
            WasmModuleBuilder.EmitLocalGet(Code, newVal);
            WasmModuleBuilder.EmitAtomicRmw(Code, cmpxchgOp, align, 0);
            WasmModuleBuilder.EmitLocalSet(Code, casResult);

            // if casResult != old, retry (br_if 0 to loop)
            WasmModuleBuilder.EmitLocalGet(Code, casResult);
            WasmModuleBuilder.EmitLocalGet(Code, target);
            Code.Add(eqOp);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.BrIf);
            WasmModuleBuilder.EmitU32Leb128(Code, 0); // br_if $loop (depth 0)

            Code.Add(WasmOpCodes.End); // end loop
        }

        /// <summary>
        /// Emits float atomic operations via CAS loop with integer reinterpret.
        /// float atomic: reinterpret to i32, CAS loop, reinterpret result back.
        /// </summary>
        private void EmitFloatAtomicViaCAS(GenericAtomic atomic, uint target, Value address, Value val, byte wasmType)
        {
            // For float atomics, we use i32 CAS on the bitwise representation
            byte intType = wasmType == WasmOpCodes.F64 ? WasmOpCodes.I64 : WasmOpCodes.I32;
            uint align = wasmType == WasmOpCodes.F64 ? 3u : 2u;
            byte loadOp = intType == WasmOpCodes.I64 ? WasmOpCodes.I64AtomicLoad : WasmOpCodes.I32AtomicLoad;
            byte cmpxchgOp = intType == WasmOpCodes.I64 ? WasmOpCodes.I64AtomicRmwCmpxchg : WasmOpCodes.I32AtomicRmwCmpxchg;
            byte eqOp = intType == WasmOpCodes.I64 ? WasmOpCodes.I64Eq : WasmOpCodes.I32Eq;
            byte reinterpretToInt = wasmType == WasmOpCodes.F64 ? WasmOpCodes.I64ReinterpretF64 : WasmOpCodes.I32ReinterpretF32;
            byte reinterpretToFloat = wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64ReinterpretI64 : WasmOpCodes.F32ReinterpretI32;

            var oldInt = AllocateNewLocal(intType);
            var oldFloat = AllocateNewLocal(wasmType);
            var newFloat = AllocateNewLocal(wasmType);
            var newInt = AllocateNewLocal(intType);
            var casResult = AllocateNewLocal(intType);

            // Determine the float arithmetic opcode
            byte floatOp = (wasmType, atomic.Kind) switch
            {
                (WasmOpCodes.F32, AtomicKind.Add) => WasmOpCodes.F32Add,
                (WasmOpCodes.F32, AtomicKind.Min) => WasmOpCodes.F32Min,
                (WasmOpCodes.F32, AtomicKind.Max) => WasmOpCodes.F32Max,
                (WasmOpCodes.F64, AtomicKind.Add) => WasmOpCodes.F64Add,
                (WasmOpCodes.F64, AtomicKind.Min) => WasmOpCodes.F64Min,
                (WasmOpCodes.F64, AtomicKind.Max) => WasmOpCodes.F64Max,
                _ => throw new NotSupportedException($"Unsupported float atomic kind: {atomic.Kind} on type 0x{wasmType:X2}")
            };

            // loop $cas_loop
            Code.Add(WasmOpCodes.Loop);
            Code.Add(WasmOpCodes.Void);

            // oldInt = atomic.load(addr)
            EmitGetLocal(address);
            WasmModuleBuilder.EmitAtomicRmw(Code, loadOp, align, 0);
            WasmModuleBuilder.EmitLocalSet(Code, oldInt);

            // oldFloat = reinterpret(oldInt)
            WasmModuleBuilder.EmitLocalGet(Code, oldInt);
            Code.Add(reinterpretToFloat);
            WasmModuleBuilder.EmitLocalSet(Code, oldFloat);

            if (atomic.Kind == AtomicKind.Exchange)
            {
                // Exchange: newFloat = val
                EmitGetLocal(val);
                WasmModuleBuilder.EmitLocalSet(Code, newFloat);
            }
            else
            {
                // newFloat = oldFloat op val
                WasmModuleBuilder.EmitLocalGet(Code, oldFloat);
                EmitGetLocal(val);
                Code.Add(floatOp);
                WasmModuleBuilder.EmitLocalSet(Code, newFloat);
            }

            // newInt = reinterpret(newFloat)
            WasmModuleBuilder.EmitLocalGet(Code, newFloat);
            Code.Add(reinterpretToInt);
            WasmModuleBuilder.EmitLocalSet(Code, newInt);

            // casResult = cmpxchg(addr, oldInt, newInt)
            EmitGetLocal(address);
            WasmModuleBuilder.EmitLocalGet(Code, oldInt);
            WasmModuleBuilder.EmitLocalGet(Code, newInt);
            WasmModuleBuilder.EmitAtomicRmw(Code, cmpxchgOp, align, 0);
            WasmModuleBuilder.EmitLocalSet(Code, casResult);

            // if casResult != oldInt, retry
            WasmModuleBuilder.EmitLocalGet(Code, casResult);
            WasmModuleBuilder.EmitLocalGet(Code, oldInt);
            Code.Add(eqOp);
            Code.Add(WasmOpCodes.I32Eqz);
            Code.Add(WasmOpCodes.BrIf);
            WasmModuleBuilder.EmitU32Leb128(Code, 0); // br_if $loop

            Code.Add(WasmOpCodes.End); // end loop

            // target = oldFloat (the value before the operation)
            WasmModuleBuilder.EmitLocalGet(Code, oldFloat);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        /// <summary>
        /// Emits an atomic compare-exchange as <c>i32.atomic.rmw.cmpxchg</c> or
        /// <c>i64.atomic.rmw.cmpxchg</c>; the result is the value previously stored at the target.
        /// </summary>
        /// <param name="atomicCAS">The atomic compare-exchange.</param>
        public virtual void GenerateCode(AtomicCAS atomicCAS)
        {
            // Thread-safe CAS using Wasm atomic cmpxchg
            var target = AllocateLocal(atomicCAS, GetWasmType(atomicCAS));
            var address = atomicCAS.Target.Resolve();
            var expected = atomicCAS.Value.Resolve();
            var desired = atomicCAS.CompareValue.Resolve();
            var wasmType = GetWasmType(atomicCAS);

            uint align = wasmType == WasmOpCodes.I64 ? 3u : 2u;
            byte cmpxchgOp = wasmType == WasmOpCodes.I64 ? WasmOpCodes.I64AtomicRmwCmpxchg : WasmOpCodes.I32AtomicRmwCmpxchg;

            // atomic.rmw.cmpxchg: stack [addr, expected, replacement] -> old_value
            EmitGetLocal(address);
            EmitGetLocal(expected);
            EmitGetLocal(desired);
            WasmModuleBuilder.EmitAtomicRmw(Code, cmpxchgOp, align, 0);
            WasmModuleBuilder.EmitLocalSet(Code, target);
        }

        // Debug
        /// <summary>Emits nothing; debug assertions are dropped on Wasm.</summary>
        /// <param name="debug">The debug assert operation.</param>
        public virtual void GenerateCode(DebugAssertOperation debug) { }
        /// <summary>Emits nothing; kernel output writes (printf-style) are dropped on Wasm.</summary>
        /// <param name="writeToOutput">The write-to-output operation.</param>
        public virtual void GenerateCode(WriteToOutput writeToOutput) { }

        /// <summary>
        /// Math.Round / Truncate / Sign are redirected to <see cref="WasmIntrinsics"/> wrappers (the
        /// .NET bodies contain throws), which are ordinary methods WITH bodies - so the call used to
        /// be compiled as a helper from the wrapper's C#, never reaching the native opcodes below.
        /// These three are emitted directly: f32/f64.nearest (round half to even), trunc, and the
        /// sign comparison.
        /// </summary>
        protected internal static bool IsNativeMathWrapper(global::ILGPU.IR.Method method) =>
            method.HasSource
            && method.Source.DeclaringType == typeof(WasmIntrinsics)
            && method.Source.Name is "Round" or "Truncate" or "Sign";

        /// <summary>True when the intrinsic's .NET return (or first parameter) type is unsigned.</summary>
        private static bool IsUnsignedIntrinsic(global::ILGPU.IR.Method method)
        {
            var mi = method.Source as System.Reflection.MethodInfo;
            var t = mi == null ? null
                : (mi.ReturnType == typeof(int) && mi.GetParameters().Length > 0 ? mi.GetParameters()[0].ParameterType : mi.ReturnType);
            return t == typeof(byte) || t == typeof(ushort) || t == typeof(char) || t == typeof(uint) || t == typeof(ulong);
        }

        private void EmitZeroConst(byte wasmType)
        {
            switch (wasmType)
            {
                case WasmOpCodes.F64: WasmModuleBuilder.EmitF64Const(Code, 0.0); break;
                case WasmOpCodes.F32: WasmModuleBuilder.EmitF32Const(Code, 0.0f); break;
                case WasmOpCodes.I64: WasmModuleBuilder.EmitI64Const(Code, 0); break;
                default: WasmModuleBuilder.EmitI32Const(Code, 0); break;
            }
        }

        // Misc
        /// <summary>
        /// Emits a call to an intrinsic or external method (or a native math wrapper) inline as
        /// Wasm instructions or a JS <c>Math</c> import call. An unhandled non-intrinsic call with a
        /// result stores the type's zero value; the kernel generator overrides this to call helpers.
        /// </summary>
        /// <param name="methodCall">The method call.</param>
        public virtual void GenerateCode(MethodCall methodCall)
        {
            var method = methodCall.Target;

            // Check if this is an intrinsic/external method that needs inline code generation
            if (method.HasSource && (method.HasFlags(global::ILGPU.IR.MethodFlags.Intrinsic) ||
                                     method.HasFlags(global::ILGPU.IR.MethodFlags.External) ||
                                     IsNativeMathWrapper(method)))
            {
                var sourceName = method.Source.Name;

                if (!methodCall.Type.IsVoidType)
                {
                    var wasmType = GetWasmType(methodCall);
                    var target = AllocateLocal(methodCall, wasmType);

                    // Load arguments
                    var argValues = new List<Value>();
                    for (int i = 0; i < methodCall.Nodes.Length; i++)
                        argValues.Add(methodCall.Nodes[i].Resolve());

                    bool handled = true;
                    switch (sourceName)
                    {
                        case "Sqrt":
                            EmitGetLocal(argValues[0]);
                            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Sqrt : WasmOpCodes.F32Sqrt);
                            break;
                        case "Abs":
                            EmitGetLocal(argValues[0]);
                            if (wasmType == WasmOpCodes.F64) Code.Add(WasmOpCodes.F64Abs);
                            else if (wasmType == WasmOpCodes.F32) Code.Add(WasmOpCodes.F32Abs);
                            else if (IsUnsignedIntrinsic(method))
                            {
                                // |unsigned| is the value itself (already on the stack).
                            }
                            else if (wasmType == WasmOpCodes.I64)
                            {
                                // (x ^ (x >> 63)) - (x >> 63)
                                WasmModuleBuilder.EmitLocalTee(Code, target);
                                WasmModuleBuilder.EmitLocalGet(Code, target);
                                WasmModuleBuilder.EmitI64Const(Code, 63);
                                Code.Add(WasmOpCodes.I64ShrS);
                                Code.Add(WasmOpCodes.I64Xor);
                                WasmModuleBuilder.EmitLocalGet(Code, target);
                                WasmModuleBuilder.EmitI64Const(Code, 63);
                                Code.Add(WasmOpCodes.I64ShrS);
                                Code.Add(WasmOpCodes.I64Sub);
                            }
                            else
                            {
                                WasmModuleBuilder.EmitLocalTee(Code, target);
                                WasmModuleBuilder.EmitLocalGet(Code, target);
                                WasmModuleBuilder.EmitI32Const(Code, 31);
                                Code.Add(WasmOpCodes.I32ShrS);
                                Code.Add(WasmOpCodes.I32Xor);
                                WasmModuleBuilder.EmitLocalGet(Code, target);
                                WasmModuleBuilder.EmitI32Const(Code, 31);
                                Code.Add(WasmOpCodes.I32ShrS);
                                Code.Add(WasmOpCodes.I32Sub);
                            }
                            break;
                        case "Floor":
                            EmitGetLocal(argValues[0]);
                            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Floor : WasmOpCodes.F32Floor);
                            break;
                        case "Ceiling":
                        case "Ceil":
                            EmitGetLocal(argValues[0]);
                            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Ceil : WasmOpCodes.F32Ceil);
                            break;
                        case "Min":
                        case "Max":
                            EmitGetLocal(argValues[0]);
                            EmitGetLocal(argValues[1]);
                            if (wasmType == WasmOpCodes.F64)
                                Code.Add(sourceName == "Min" ? WasmOpCodes.F64Min : WasmOpCodes.F64Max);
                            else if (wasmType == WasmOpCodes.F32)
                                Code.Add(sourceName == "Min" ? WasmOpCodes.F32Min : WasmOpCodes.F32Max);
                            else
                            {
                                // select(a, b, a < b) for Min / a > b for Max, compared at the operand
                                // WIDTH and SIGNEDNESS. (This used to tee/set/drop its way into a stack
                                // underflow, and compared i64 and unsigned operands as signed i32.)
                                EmitGetLocal(argValues[0]);
                                EmitGetLocal(argValues[1]);
                                bool u = IsUnsignedIntrinsic(method);
                                bool wide = wasmType == WasmOpCodes.I64;
                                Code.Add(sourceName == "Min"
                                    ? (wide ? (u ? WasmOpCodes.I64LtU : WasmOpCodes.I64LtS) : (u ? WasmOpCodes.I32LtU : WasmOpCodes.I32LtS))
                                    : (wide ? (u ? WasmOpCodes.I64GtU : WasmOpCodes.I64GtS) : (u ? WasmOpCodes.I32GtU : WasmOpCodes.I32GtS)));
                                Code.Add(WasmOpCodes.Select);
                            }
                            break;
                        // Round / Truncate are native: nearest = round half to EVEN (Math.Round's
                        // default), trunc = toward zero. They used to call the JS Math imports - JS
                        // Math.round rounds halves UP and there is no JS "truncate", so no call was
                        // emitted at all (MathF.Round(2.5f) came back 0).
                        case "Round":
                            EmitGetLocal(argValues[0]);
                            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Nearest : WasmOpCodes.F32Nearest);
                            break;
                        case "Truncate":
                            EmitGetLocal(argValues[0]);
                            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Trunc : WasmOpCodes.F32Trunc);
                            break;
                        case "Sign":
                            {
                                // (x > 0) - (x < 0) as an i32 (Math.Sign returns int; NaN gives 0).
                                var argType = GetWasmTypeFromIR(argValues[0].Type);
                                bool u = IsUnsignedIntrinsic(method);
                                EmitGetLocal(argValues[0]);
                                EmitZeroConst(argType);
                                Code.Add(argType switch
                                {
                                    WasmOpCodes.F64 => WasmOpCodes.F64Gt,
                                    WasmOpCodes.F32 => WasmOpCodes.F32Gt,
                                    WasmOpCodes.I64 => u ? WasmOpCodes.I64GtU : WasmOpCodes.I64GtS,
                                    _ => u ? WasmOpCodes.I32GtU : WasmOpCodes.I32GtS,
                                });
                                EmitGetLocal(argValues[0]);
                                EmitZeroConst(argType);
                                Code.Add(argType switch
                                {
                                    WasmOpCodes.F64 => WasmOpCodes.F64Lt,
                                    WasmOpCodes.F32 => WasmOpCodes.F32Lt,
                                    WasmOpCodes.I64 => u ? WasmOpCodes.I64LtU : WasmOpCodes.I64LtS,
                                    _ => u ? WasmOpCodes.I32LtU : WasmOpCodes.I32LtS,
                                });
                                Code.Add(WasmOpCodes.I32Sub);
                                if (wasmType == WasmOpCodes.I64) Code.Add(WasmOpCodes.I64ExtendI32S);
                                break;
                            }
                        case "ReciprocalSqrt":
                        case "Rsqrt":
                            if (wasmType == WasmOpCodes.F64)
                            {
                                WasmModuleBuilder.EmitF64Const(Code, 1.0);
                                EmitGetLocal(argValues[0]);
                                Code.Add(WasmOpCodes.F64Sqrt);
                                Code.Add(WasmOpCodes.F64Div);
                            }
                            else
                            {
                                WasmModuleBuilder.EmitF32Const(Code, 1.0f);
                                EmitGetLocal(argValues[0]);
                                Code.Add(WasmOpCodes.F32Sqrt);
                                Code.Add(WasmOpCodes.F32Div);
                            }
                            break;
                        case "Rcp":
                            if (wasmType == WasmOpCodes.F64)
                            {
                                WasmModuleBuilder.EmitF64Const(Code, 1.0);
                                EmitGetLocal(argValues[0]);
                                Code.Add(WasmOpCodes.F64Div);
                            }
                            else
                            {
                                WasmModuleBuilder.EmitF32Const(Code, 1.0f);
                                EmitGetLocal(argValues[0]);
                                Code.Add(WasmOpCodes.F32Div);
                            }
                            break;
                        // Trig/Log/Exp via Math imports
                        case "Sin":
                        case "Cos":
                        case "Tan":
                        case "Asin":
                        case "Acos":
                        case "Atan":
                        case "Sinh":
                        case "Cosh":
                        case "Tanh":
                        case "Exp":
                        case "Log":
                        case "Log2":
                        case "Log10":
                            {
                                string mathName = sourceName.ToLowerInvariant();
                                EmitGetLocal(argValues[0]);
                                if (wasmType == WasmOpCodes.F32)
                                    Code.Add(WasmOpCodes.F64PromoteF32);
                                if (MathImports.TryGetValue(mathName, out var funcIdx))
                                    WasmModuleBuilder.EmitCall(Code, funcIdx);
                                if (wasmType == WasmOpCodes.F32)
                                    Code.Add(WasmOpCodes.F32DemoteF64);
                                break;
                            }
                        case "Pow":
                        case "Atan2":
                            {
                                string mathName = sourceName.ToLowerInvariant();
                                EmitGetLocal(argValues[0]);
                                EmitGetLocal(argValues[1]);
                                if (MathImports.TryGetValue(mathName, out var funcIdx))
                                    WasmModuleBuilder.EmitCall(Code, funcIdx);
                                break;
                            }
                        case "IEEERemainder":
                            {
                                // x - y * nearest(x / y). (This emitted x / y alone, marked "approximate".)
                                bool d = wasmType == WasmOpCodes.F64;
                                EmitGetLocal(argValues[0]);
                                EmitGetLocal(argValues[1]);
                                EmitGetLocal(argValues[0]);
                                EmitGetLocal(argValues[1]);
                                Code.Add(d ? WasmOpCodes.F64Div : WasmOpCodes.F32Div);
                                Code.Add(d ? WasmOpCodes.F64Nearest : WasmOpCodes.F32Nearest);
                                Code.Add(d ? WasmOpCodes.F64Mul : WasmOpCodes.F32Mul);
                                Code.Add(d ? WasmOpCodes.F64Sub : WasmOpCodes.F32Sub);
                                break;
                            }
                        // XMath.RoundToEven / RoundAwayFromZero are [IntrinsicImplementation]s, so they
                        // arrive here by name. They used to fall to the default below and return 0.
                        case "RoundToEven":
                            EmitGetLocal(argValues[0]);
                            Code.Add(wasmType == WasmOpCodes.F64 ? WasmOpCodes.F64Nearest : WasmOpCodes.F32Nearest);
                            break;
                        case "RoundAwayFromZero":
                            {
                                // t = trunc(x); |x - t| >= 0.5 ? t + copysign(1, x) : t  (x - t is exact)
                                bool d = wasmType == WasmOpCodes.F64;
                                EmitGetLocal(argValues[0]);
                                Code.Add(d ? WasmOpCodes.F64Trunc : WasmOpCodes.F32Trunc);
                                WasmModuleBuilder.EmitLocalSet(Code, target);
                                WasmModuleBuilder.EmitLocalGet(Code, target);
                                if (d) WasmModuleBuilder.EmitF64Const(Code, 1.0); else WasmModuleBuilder.EmitF32Const(Code, 1.0f);
                                EmitGetLocal(argValues[0]);
                                Code.Add(d ? WasmOpCodes.F64Copysign : WasmOpCodes.F32Copysign);
                                Code.Add(d ? WasmOpCodes.F64Add : WasmOpCodes.F32Add);
                                WasmModuleBuilder.EmitLocalGet(Code, target);
                                EmitGetLocal(argValues[0]);
                                WasmModuleBuilder.EmitLocalGet(Code, target);
                                Code.Add(d ? WasmOpCodes.F64Sub : WasmOpCodes.F32Sub);
                                Code.Add(d ? WasmOpCodes.F64Abs : WasmOpCodes.F32Abs);
                                if (d) WasmModuleBuilder.EmitF64Const(Code, 0.5); else WasmModuleBuilder.EmitF32Const(Code, 0.5f);
                                Code.Add(d ? WasmOpCodes.F64Ge : WasmOpCodes.F32Ge);
                                Code.Add(WasmOpCodes.Select);
                                break;
                            }
                        default:
                            // A value-returning intrinsic with no Wasm implementation. This used to fall
                            // through to "return 0" below - a silently wrong result (XMath.RoundToEven
                            // came back 0). Fail the compile instead.
                            throw new NotSupportedException(
                                $"Wasm backend: intrinsic '{method.Source.DeclaringType?.FullName}.{sourceName}' has no Wasm implementation.");
                    }

                    if (handled)
                    {
                        WasmModuleBuilder.EmitLocalSet(Code, target);
                        return;
                    }
                }
            }

            // Non-intrinsic call - return zero for now
            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] WARNING: Unhandled non-intrinsic MethodCall returning 0: {(methodCall.Target.HasSource ? methodCall.Target.Source.Name : methodCall.Target.Name)} (void={methodCall.Type.IsVoidType})");
            if (!methodCall.Type.IsVoidType)
            {
                var target2 = AllocateLocal(methodCall, GetWasmType(methodCall));
                EmitDefaultValue(GetWasmType(methodCall));
                WasmModuleBuilder.EmitLocalSet(Code, target2);
            }
        }

        // Control Flow
        /// <summary>Base handler: emits <c>return</c>. The kernel generator overrides this.</summary>
        /// <param name="returnTerminator">The return terminator.</param>
        public virtual void GenerateCode(ReturnTerminator returnTerminator)
        {
            Code.Add(WasmOpCodes.Return);
        }

        /// <summary>Base handler: emits nothing. Branches are emitted by the kernel generator's state machine.</summary>
        /// <param name="branch">The branch terminator.</param>
        public virtual void GenerateCode(UnconditionalBranch branch) { }
        /// <summary>Base handler: emits nothing. Branches are emitted by the kernel generator's state machine.</summary>
        /// <param name="branch">The branch terminator.</param>
        public virtual void GenerateCode(IfBranch branch) { }
        /// <summary>Base handler: emits nothing. Branches are emitted by the kernel generator's state machine.</summary>
        /// <param name="branch">The branch terminator.</param>
        public virtual void GenerateCode(SwitchBranch branch) { }
        /// <summary>
        /// Inline PTX (<c>CudaAsm.Emit</c>) cannot run here: throws <see cref="UnsupportedKernelFeatureException"/>. A block
        /// behind <c>if (CudaAsm.IsSupported)</c> never gets here (BrowserAcceleratorSpecializer folds the condition and the
        /// branch is removed); this one is unguarded. It used to emit nothing: the kernel ran without it, wrong values.
        /// </summary>
        /// <param name="emit">The language emit value.</param>
        public virtual void GenerateCode(LanguageEmitValue emit) =>
            throw UnsupportedKernelFeatureException.InlinePtx(global::ILGPU.Runtime.AcceleratorType.Wasm, Method?.Name);

        #endregion

        #region Dispatch

        /// <summary>
        /// Generates code for a value using the visitor pattern, then rounds a low-precision arithmetic result to its type.
        /// </summary>
        protected void GenerateCodeFor(Value value)
        {
            GenerateCodeForCore(value);
            RoundLowPrecisionResult(value);
        }

        /// <summary>
        /// Rounds the result of an arithmetic operation (or a call / intrinsic) whose type Wasm holds in an f32 (Half,
        /// bf16, FP8, FP4) to that type, in place: the managed operators round each result ((T)((float)a op (float)b)),
        /// and without this the value stayed f32-exact until a store (LowPrecisionArithmetic_HalfAndBFloat16_RoundEachResult).
        /// </summary>
        private void RoundLowPrecisionResult(Value value)
        {
            if (value is not (ArithmeticValue or MethodCall))
                return;
            var lowp = value.BasicValueType;
            if (lowp != BasicValueType.Float16 && lowp != BasicValueType.BFloat16 && lowp != BasicValueType.Float8E4M3
                && lowp != BasicValueType.Float8E5M2 && lowp != BasicValueType.Float4E2M1)
                return;
            if (!_localMap.TryGetValue(GetValueKey(value), out var local))
                return;
            TouchLocal(local);
            WasmModuleBuilder.EmitLocalGet(Code, local);
            switch (lowp)
            {
                case BasicValueType.Float16: EmitF32ToF16(); EmitF16ToF32(); break;
                case BasicValueType.BFloat16: EmitF32ToBF16(); EmitBF16ToF32(); break;
                case BasicValueType.Float4E2M1: EmitF32ToFP4(); EmitFP4ToF32(); break;
                default:
                    bool isE4M3 = lowp == BasicValueType.Float8E4M3;
                    EmitF32ToFP8(isE4M3);
                    EmitFP8ToF32(isE4M3);
                    break;
            }
            WasmModuleBuilder.EmitLocalSet(Code, local);
        }

        private void GenerateCodeForCore(Value value)
        {
            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-IR] Visit: {value.GetType().Name} Type={value.Type} IsVoid={value.Type.IsVoidType}");

            // Void values that need no code, named one by one (any other void value goes to the dispatcher below, which
            // generates it or throws: a skipped node with an effect is a silent miscompile). Debug assertions and kernel
            // output writes (printf-style) have no effect on any value; Wasm implements neither. An inline-language block
            // (CudaAsm.Emit: PTX text) is NOT skipped: it goes to the dispatcher, which throws (it used to be skipped here,
            // so the kernel ran without the instruction). A void MethodCall must reach the dispatcher:
            // `void Helper(int a, ref int b)` writes through its ref parameter (without that the kernel codegen silently
            // dropped the call site).
            if (value.Type.IsVoidType && value is DebugAssertOperation or WriteToOutput)
            {
                if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-IR] Skipping void value: {value.GetType().Name}");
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
                    GenerateCode(v);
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

                // Memory
                case global::ILGPU.IR.Values.Load v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.Store v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LoadElementAddress v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.SubViewValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LoadFieldAddress v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.Alloca v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.NewView v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.MemoryBarrier v:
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
                case global::ILGPU.IR.Values.ViewCast v:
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
                case global::ILGPU.IR.Values.Barrier v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.PredicateBarrier v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.Broadcast v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.WarpShuffle v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.SubWarpShuffle v:
                    GenerateCode(v);
                    break;

                // Alignment
                case global::ILGPU.IR.Values.AlignTo v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.AsAligned v:
                    GenerateCode(v);
                    break;

                // Misc
                case global::ILGPU.IR.Values.Predicate v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.DebugAssertOperation v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.WriteToOutput v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.DynamicMemoryLengthValue v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.GetViewLength v:
                    GenerateCode(v);
                    break;
                case global::ILGPU.IR.Values.LanguageEmitValue v:
                    GenerateCode(v);
                    break;

                default:
                    // An IR value with no code here must never compile: skipping it left its local at 0, a valid module
                    // with silently wrong results (an ArrayView.Cast read and wrote address 0 until 6f5fa0a; SubViewValue
                    // before it). Wasm/CLAUDE.md "Unhandled IR values THROW".
                    throw new NotSupportedException(
                        $"Wasm backend: unhandled IR value type '{value.GetType().Name}' (IR type {value.Type}, value {value}) " +
                        $"in method '{Method?.Name ?? "unknown"}'. " +
                        $"This IR node type must be implemented or added as an explicit case.");
            }
        }

        #endregion
    }
}
