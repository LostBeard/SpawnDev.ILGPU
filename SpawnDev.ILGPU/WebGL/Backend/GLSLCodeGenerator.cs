// ---------------------------------------------------------------------------------------
//                                 SpawnDev.ILGPU.WebGL
//                        Copyright (c) 2024 SpawnDev Project
//
// File: GLSLCodeGenerator.cs
//
// Base GLSL ES 3.0 code generator implementing IBackendCodeGenerator for WebGL backend.
// Uses Transform Feedback to emulate compute shaders via vertex shader output.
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
using global::ILGPU.Util;
using SpawnDev.ILGPU.CodeGen;
using System.Text;
using System.Linq;

namespace SpawnDev.ILGPU.WebGL.Backend
{
    /// <summary>
    /// Base class for GLSL ES 3.0 code generation. Generates GLSL vertex shader source
    /// from ILGPU IR values by implementing the IBackendCodeGenerator interface.
    /// Transform Feedback captures output varyings to emulate compute shader buffers.
    /// </summary>
    public abstract partial class GLSLCodeGenerator : IBackendCodeGenerator<StringBuilder>
    {
        #region Nested Types

        /// <summary>
        /// Generation arguments for GLSL code generator construction.
        /// </summary>
        public readonly struct GeneratorArgs
        {
            /// <summary>Creates the arguments with empty output-varying, binding and body-struct collections.</summary>
            /// <param name="backend">The parent backend.</param>
            /// <param name="typeGenerator">The type generator.</param>
            /// <param name="entryPoint">The kernel entry point.</param>
            /// <param name="sharedAllocations">Shared memory allocations.</param>
            /// <param name="dynamicSharedAllocations">Dynamic shared memory allocations.</param>
            public GeneratorArgs(
                WebGLBackend backend,
                GLSLTypeGenerator typeGenerator,
                EntryPoint entryPoint,
                AllocaKindInformation sharedAllocations,
                AllocaKindInformation dynamicSharedAllocations)
            {
                Backend = backend;
                TypeGenerator = typeGenerator;
                EntryPoint = entryPoint;
                SharedAllocations = sharedAllocations;
                DynamicSharedAllocations = dynamicSharedAllocations;
                OutputVaryings = new List<OutputVaryingInfo>();
                ParameterBindings = new List<KernelParameterBinding>();
                BodyStructTypeIdsToSkip = new HashSet<long>();
                BodyStructManifest = new List<BodyStructBindingEntry>();
                HelperPackedViewParams = new Dictionary<(long, int), PackedViewParamInfo>();
                HelperPrototypes = new List<string>();
                GroupFeatures = new List<string>();
            }

            /// <summary>
            /// The group-communication features the kernel or one of its helpers uses (SharedMemory.Allocate,
            /// Group.Barrier, Group.Broadcast), in the order the generators met them. They are exact in a group of ONE
            /// thread (the private array is the group's memory, the barrier waits for nobody, thread 0 broadcasts to
            /// itself) and impossible in a larger one: <see cref="WebGLCompiledKernel.GroupFeatures"/>, refused by a launch
            /// with more than one thread per group (WebGLAccelerator.RunKernel). Lock it when adding.
            /// </summary>
            public List<string> GroupFeatures { get; }

            /// <summary>
            /// The signature of every [NoInlining] helper (GLSLFunctionGenerator), each ending in ';'. WebGLBackend writes them
            /// after the struct definitions at the top of the shader: helpers are emitted in an order of their own, and a
            /// helper calling another one that came later failed with "'fn_...' : no matching overloaded function found"
            /// (HelperFunction_FloatDivisionSqrtSinLog_CompileAndMatchHost, 2026-11-28). Lock it when adding.
            /// </summary>
            public List<string> HelperPrototypes { get; }

            /// <summary>The parent backend.</summary>
            public WebGLBackend Backend { get; }
            /// <summary>The type generator.</summary>
            public GLSLTypeGenerator TypeGenerator { get; }
            /// <summary>The kernel entry point.</summary>
            public EntryPoint EntryPoint { get; }
            /// <summary>Shared memory allocations.</summary>
            public AllocaKindInformation SharedAllocations { get; }
            /// <summary>Dynamic shared memory allocations.</summary>
            public AllocaKindInformation DynamicSharedAllocations { get; }
            /// <summary>Output varying metadata populated by the kernel code generator for TF.</summary>
            public List<OutputVaryingInfo> OutputVaryings { get; }
            /// <summary>Parameter binding metadata populated by the kernel code generator.</summary>
            public List<KernelParameterBinding> ParameterBindings { get; }
            /// <summary>StructureType.Id values for body-struct kernel parameters whose
            /// GLSL struct definitions should NOT be emitted (their fields are
            /// decomposed into per-field samplers).</summary>
            public HashSet<long> BodyStructTypeIdsToSkip { get; }
            /// <summary>Per-field metadata for body-struct kernel parameters. Consumed
            /// at dispatch time by WebGLAccelerator to decompose body-struct args into
            /// per-field buffer_ref entries.</summary>
            public List<BodyStructBindingEntry> BodyStructManifest { get; }
            /// <summary>Packed-4-bit (FP4/QInt4/QUInt4) view params passed BY VALUE into a
            /// [NoInlining] helper, keyed by (helper Method.Id, helper param Index). GLSL ES 3.0
            /// has no pointer types, so a packed-4-bit ArrayView fn-param is passed as a sampler
            /// TRIPLE (isampler2D + _tileW + _offset). The kernel generator populates this during
            /// its MethodCall scan (it knows the SOURCE kernel param's CLR type, hence QUInt4 vs
            /// QInt4 signedness); the helper generator (GLSLFunctionGenerator) reads it to emit the
            /// sampler-triple signature + the 8-nibbles/word texelFetch load. Without it the view
            /// param collapsed to a scalar `float`/`int` and the load produced an undeclared-var /
            /// garbage decode (the helper-gen packed-4-bit gap).</summary>
            public Dictionary<(long MethodId, int ParamIndex), PackedViewParamInfo> HelperPackedViewParams { get; }
        }

        /// <summary>
        /// Describes a packed-4-bit view param passed into a helper fn (see
        /// <see cref="GeneratorArgs.HelperPackedViewParams"/>).
        /// </summary>
        public readonly struct PackedViewParamInfo
        {
            /// <summary>Creates the info.</summary>
            /// <param name="isFloat4">True for FP4 (Float4E2M1).</param>
            /// <param name="isUnsigned">True for QUInt4; ignored when <paramref name="isFloat4"/> is true.</param>
            public PackedViewParamInfo(bool isFloat4, bool isUnsigned)
            {
                IsFloat4 = isFloat4;
                IsUnsigned = isUnsigned;
            }
            /// <summary>FP4 (Float4E2M1): decode each nibble with _e2m1_to_f32. Otherwise QInt4/QUInt4.</summary>
            public bool IsFloat4 { get; }
            /// <summary>QUInt4 (zero-extend 0..15). Ignored when <see cref="IsFloat4"/>.</summary>
            public bool IsUnsigned { get; }
        }

        /// <summary>
        /// Represents a variable in GLSL code.
        /// </summary>
        public class Variable
        {
            /// <summary>Creates a variable.</summary>
            /// <param name="name">The GLSL identifier.</param>
            /// <param name="type">The GLSL type name.</param>
            public Variable(string name, string type)
            {
                Name = name;
                Type = type;
            }

            /// <summary>The GLSL identifier.</summary>
            public string Name { get; }
            /// <summary>The GLSL type name (for example <c>int</c>, <c>vec2</c>, <c>struct_3</c>).</summary>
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
        /// <summary>Maps IR values to their GLSL variables.</summary>
        protected readonly Dictionary<Value, Variable> valueVariables = new();
        private readonly Dictionary<BasicBlock, string> blockLabels = new();
        // True while emitting a multi-block body: Declare() writes every declaration into
        // VariableBuilder, which is spliced in at function scope, so a variable defined inside
        // one structured branch or loop body is visible wherever it is used.
        /// <summary>When true, <see cref="Declare"/> writes declarations into <see cref="VariableBuilder"/> (function scope).</summary>
        protected bool HoistDeclarations { get; set; } = false;

        /// <summary>Initializes the generator for <paramref name="method"/> and finds its loops.</summary>
        /// <param name="args">The shared generator arguments.</param>
        /// <param name="method">The IR method to generate.</param>
        /// <param name="allocas">The method's allocations.</param>
        protected GLSLCodeGenerator(in GeneratorArgs args, Method method, Allocas allocas)
        {
            Backend = args.Backend;
            TypeGenerator = args.TypeGenerator;
            Method = method;
            Allocas = allocas;
            Builder = new StringBuilder();
            _groupFeatures = args.GroupFeatures;

            _loops = method.Blocks.CreateCFG().CreateLoops();
        }

        #endregion

        #region Properties

        /// <summary>The parent WebGL backend.</summary>
        public WebGLBackend Backend { get; }
        /// <summary>Maps IR types to GLSL type names.</summary>
        public GLSLTypeGenerator TypeGenerator { get; }
        /// <summary>The IR method being generated.</summary>
        public Method Method { get; }
        /// <summary>The method's allocations.</summary>
        public Allocas Allocas { get; }
        /// <summary>The GLSL source being generated for this method.</summary>
        public StringBuilder Builder { get; protected set; }
        /// <summary>Hoisted variable declarations, spliced in at function scope for multi-block bodies.</summary>
        public StringBuilder VariableBuilder { get; } = new StringBuilder();
        /// <summary>The backend's intrinsic implementation provider.</summary>
        public global::ILGPU.IR.Intrinsics.IntrinsicImplementationProvider<GLSLIntrinsic.Handler> ImplementationProvider => Backend.IntrinsicProvider;
        /// <summary>Current indentation depth (four spaces per level).</summary>
        protected int IndentLevel { get; set; } = 0;

        #endregion

        #region IBackendCodeGenerator

        /// <summary>Writes the shader header (declarations that precede the function code).</summary>
        /// <param name="builder">The target builder.</param>
        public abstract void GenerateHeader(StringBuilder builder);
        /// <summary>Generates the GLSL code for <see cref="Method"/> into <see cref="Builder"/>.</summary>
        public abstract void GenerateCode();
        /// <summary>No-op: GLSL constants are emitted inline.</summary>
        /// <param name="builder">The target builder (unused).</param>
        public void GenerateConstants(StringBuilder builder) { }
        /// <summary>Appends this generator's <see cref="Builder"/> to <paramref name="builder"/>.</summary>
        /// <param name="builder">The target builder.</param>
        public void Merge(StringBuilder builder) => builder.Append(Builder);

        #endregion

        #region Variable Management

        /// <summary>Creates a new <c>v_N</c> variable of the value's GLSL type and binds it to <paramref name="value"/>.</summary>
        /// <param name="value">The IR value.</param>
        /// <returns>The new variable.</returns>
        protected Variable Allocate(Value value)
        {
            var name = $"v_{varCounter++}";
            var type = TypeGenerator[value.Type];
            var variable = new Variable(name, type);
            valueVariables[value] = variable;
            return variable;
        }

        /// <summary>Creates a new unbound <c>v_N</c> variable of the GLSL type for <paramref name="type"/>.</summary>
        /// <param name="type">The IR type.</param>
        /// <returns>The new variable.</returns>
        protected Variable AllocateType(TypeNode type)
        {
            var name = $"v_{varCounter++}";
            var glslType = TypeGenerator[type];
            return new Variable(name, glslType);
        }

        /// <summary>Returns the variable bound to <paramref name="value"/>, allocating one if none exists.</summary>
        /// <param name="value">The IR value.</param>
        /// <returns>The bound variable.</returns>
        public Variable Load(Value value)
        {
            if (!valueVariables.TryGetValue(value, out var variable))
            {
                variable = Allocate(value);
            }
            return variable;
        }

        /// <summary>Same as <see cref="Load(Value)"/>; used by the intrinsic generators.</summary>
        /// <param name="value">The IR value.</param>
        /// <returns>The bound variable.</returns>
        public Variable LoadIntrinsicValue(Value value) => Load(value);

        /// <summary>Binds <paramref name="value"/> to an existing <paramref name="variable"/> (an alias, no declaration).</summary>
        /// <param name="value">The IR value.</param>
        /// <param name="variable">The variable to bind.</param>
        protected void Bind(Value value, Variable variable)
        {
            valueVariables[value] = variable;
        }

        /// <summary>Names of variables already declared in the shader source.</summary>
        protected readonly HashSet<string> declaredVariables = new();
        /// <summary>Names of declared <c>bool</c> variables (GLSL needs the logical operators for them).</summary>
        protected readonly HashSet<string> booleanVariables = new();
        // Maps LAEA pointer variable names to their array[index] expressions
        /// <summary>Maps a LoadArrayElementAddress variable name to its <c>array[index]</c> expression.</summary>
        protected readonly Dictionary<string, string> _leaArrayExprs = new();
        // Maps Alloca value variable names to their GLSL array names
        /// <summary>Maps an Alloca/NewArray variable name to its GLSL local array name.</summary>
        protected readonly Dictionary<string, string> _allocaArrayNames = new();
        // Tracks Alloca values for array declarations
        /// <summary>Counter for unique <c>local_arr_N</c> array names.</summary>
        protected int _localArrayCounter = 0;

        /// <summary>
        /// Declares <paramref name="variable"/> once (later calls are ignored), into <see cref="VariableBuilder"/>
        /// when <see cref="HoistDeclarations"/> is set, otherwise inline.
        /// </summary>
        /// <param name="variable">The variable to declare.</param>
        protected void Declare(Variable variable)
        {
            if (declaredVariables.Contains(variable.Name)) return;
            declaredVariables.Add(variable.Name);

            // Track boolean variables for operator selection (GLSL requires && || for booleans)
            if (variable.Type == "bool")
                booleanVariables.Add(variable.Name);

            if (HoistDeclarations)
            {
                VariableBuilder.Append("    ");
                VariableBuilder.Append(variable.Type);
                VariableBuilder.Append(" ");
                VariableBuilder.Append(variable.Name);
                VariableBuilder.AppendLine(";");
            }
            else
            {
                AppendIndent();
                Builder.Append(variable.Type);
                Builder.Append(" ");
                Builder.Append(variable.Name);
                Builder.AppendLine(";");
            }
        }

        /// <summary>
        /// Emit a typed GLSL variable declaration with initializer when this name is not yet
        /// declared in shader source. Returns true if a new declaration was emitted.
        /// </summary>
        protected bool TryEmitDeclaration(string name, string glslType, string initializer, bool initializerIsDefault = false)
        {
            if (!declaredVariables.Add(name))
                return false;

            if (glslType == "bool")
                booleanVariables.Add(name);

            string line = $"{glslType} {name} = {initializer};";
            if (!HoistDeclarations)
                AppendLine(line);
            else if (initializerIsDefault)
                VariableBuilder.AppendLine($"    {line}");
            else
            {
                // A hoisted declaration runs at function entry, so it gets a default and the value is assigned where
                // it is computed. Hoisting `type v = expr;` itself evaluated expr before its operands were computed
                // (they still held their defaults): the first copy of a helper the generator inlines read 0 for its
                // 64-bit conversions, and SpawnDev.Codecs' AV1 16/32-point transforms came out wrong on WebGL
                // (2026-10-28). A struct is declared without an initializer (`struct_N(0)` does not compile); the
                // assignment below precedes every use.
                VariableBuilder.AppendLine(glslType.StartsWith("struct_")
                    ? $"    {glslType} {name};"
                    : $"    {glslType} {name} = {GetDefaultValue(glslType)};");
                AppendLine($"{name} = {initializer};");
            }
            return true;
        }

        /// <summary>
        /// Declare or assign an int LEA pointer variable used for buffer/alloca indexing.
        /// </summary>
        protected void EmitLeaIntPointer(Variable target, string offsetExpr, string comment = "")
        {
            string init = $"int({offsetExpr})";
            string suffix = string.IsNullOrEmpty(comment) ? "" : $" // {comment}";
            if (!TryEmitDeclaration(target.Name, "int", init))
                AppendLine($"{target.Name} = {init};{suffix}");
        }

        /// <summary>
        /// Declare or assign a variable of the given GLSL type.
        /// </summary>
        protected void EmitTypedAssignment(Variable target, string glslType, string valueExpr, string comment = "")
        {
            string suffix = string.IsNullOrEmpty(comment) ? "" : $" // {comment}";
            if (!TryEmitDeclaration(target.Name, glslType, valueExpr))
                AppendLine($"{target} = {valueExpr};{suffix}");
        }

        #endregion

        #region Type Casting Helpers

        /// <summary>
        /// Wraps a variable reference in a GLSL type cast if the source type
        /// differs from the target type. Struct types are excluded from casting.
        /// </summary>
        protected static string CastIfNeeded(Variable source, string targetType)
        {
            if (source.Type == targetType) return source.ToString();
            // Don't cast struct types
            if (targetType.StartsWith("struct_") || source.Type.StartsWith("struct_")) return source.ToString();
            // Don't cast booleans
            if (targetType == "bool" || source.Type == "bool") return source.ToString();
            return $"{targetType}({source})";
        }

        /// <summary>
        /// Wraps a string expression in a GLSL type cast if the inferred type
        /// differs from the target type.
        /// </summary>
        protected static string CastIfNeeded(string expression, string targetType)
        {
            // For raw string expressions we can't infer source type, so wrap if target is numeric
            if (targetType == "int" || targetType == "uint" || targetType == "float")
                return $"{targetType}({expression})";
            return expression;
        }

        /// <summary>
        /// Returns a GLSL default/zero value expression for the given type.
        /// </summary>
        protected static string GetDefaultValue(string glslType)
        {
            return glslType switch
            {
                "int" => "0",
                "uint" => "0u",
                "float" => "0.0",
                "bool" => "false",
                "vec2" => "vec2(0.0)",
                "vec3" => "vec3(0.0)",
                "vec4" => "vec4(0.0)",
                "emu_f64i" => "emu_f64i(0u, 0u)",
                "ivec2" => "ivec2(0)",
                "ivec3" => "ivec3(0)",
                "ivec4" => "ivec4(0)",
                "uvec2" => "uvec2(0u)",
                "uvec3" => "uvec3(0u)",
                "uvec4" => "uvec4(0u)",
                _ => $"{glslType}(0)"
            };
        }

        /// <summary>
        /// GLSL ES 3.0 struct constructor with one argument per field (nested structs recurse).
        /// Single-arg <c>struct_N(0)</c> is rejected by ANGLE ("constructor parameters does not
        /// match structure fields") - BVHRayTraversalTest / rc.16 fn-def Bug D.
        /// </summary>
        protected string GetStructDefaultInitializer(global::ILGPU.IR.Types.StructureType structType)
        {
            string glslType = TypeGenerator[structType];
            var sb = new StringBuilder();
            sb.Append(glslType);
            sb.Append('(');
            for (int i = 0; i < structType.NumFields; i++)
            {
                if (i > 0) sb.Append(", ");
                var fieldNode = structType.Fields[i];
                string fieldGlslType = TypeGenerator[fieldNode];
                if (fieldNode is global::ILGPU.IR.Types.StructureType nested
                    && fieldGlslType.StartsWith("struct_"))
                    sb.Append(GetStructDefaultInitializer(nested));
                else
                    sb.Append(GetDefaultValue(fieldGlslType));
            }
            sb.Append(')');
            return sb.ToString();
        }

        #endregion

        #region Label Management

        /// <summary>Returns a new unique label name for this method.</summary>
        /// <returns>The label name.</returns>
        protected string DeclareLabel() => $"L_{Method.Id}_{labelCounter++}";

        /// <summary>Returns the label name for <paramref name="block"/>, creating it on first use.</summary>
        /// <param name="block">The block.</param>
        /// <returns>The label name.</returns>
        protected string GetBlockLabel(BasicBlock block)
        {
            if (!blockLabels.TryGetValue(block, out var label))
            {
                label = DeclareLabel();
                blockLabels[block] = label;
            }
            return label;
        }

        /// <summary>No-op: GLSL has no labels or goto.</summary>
        /// <param name="label">The label name.</param>
        protected void MarkLabel(string label) { }

        #endregion

        #region Code Emission Helpers

        /// <summary>Appends four spaces per <see cref="IndentLevel"/> to <see cref="Builder"/>.</summary>
        protected void AppendIndent()
        {
            for (int i = 0; i < IndentLevel; i++)
                Builder.Append("    ");
        }

        /// <summary>Increases the indent level by one.</summary>
        protected void PushIndent() => IndentLevel++;
        /// <summary>Decreases the indent level by one.</summary>
        protected void PopIndent() => IndentLevel--;

        /// <summary>Appends an indented line to <see cref="Builder"/>.</summary>
        /// <param name="line">The line text.</param>
        protected void AppendLine(string line)
        {
            AppendIndent();
            Builder.AppendLine(line);
        }

        /// <summary>Appends a line to <see cref="Builder"/> without indentation.</summary>
        /// <param name="line">The line text.</param>
        protected void AppendLineRaw(string line) => Builder.AppendLine(line);

        /// <summary>Writes the opening brace of a function body and indents.</summary>
        protected void BeginFunctionBody()
        {
            Builder.AppendLine("{");
            PushIndent();
        }

        /// <summary>Unindents and writes the closing brace of a function body.</summary>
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
        /// <c>u64_mul_u32</c> (GLSLEmulationLibrary) do four 16-bit partial products where the general <c>u64_mul</c>
        /// adds the two cross products of the high words (the shape of fixed-point transforms; see the WGSL generator).
        /// Null when <paramref name="value"/> is not such a product.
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
        /// The 32-bit value a 64-bit multiply operand was widened from, as an int (<paramref name="signed"/>) or uint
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
                {
                    if (c < int.MinValue || c > int.MaxValue)
                        return null;
                    // GLSL has no literal for int.MinValue (the minus is an operator on 2147483648, which is not an int)
                    return c == int.MinValue ? "(-2147483647 - 1)" : $"({c})";
                }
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
                return signed ? $"int({widened}.x)" : $"{widened}.x";
            }
            return null;
        }

        #endregion

        #region IR Traversal

        /// <summary>
        /// Emits the method body: local allocations first, then a single block directly (including its
        /// terminator), or multiple blocks through the structured walker with all declarations hoisted to
        /// function scope.
        /// </summary>
        protected void GenerateCodeInternal()
        {
            var blocks = Method.Blocks;
            SetupAllocations(Allocas.LocalAllocations, MemoryAddressSpace.Local);

            if (blocks.Count == 1)
            {
                HoistDeclarations = false;
                var theBlock = blocks.First();
                foreach (var valueEntry in theBlock)
                    GenerateCodeFor(valueEntry.Value);
                // BasicBlock iteration yields only values, not the terminator
                // (BasicBlock.cs:241 iterates basicBlock.values; Terminator is
                // stored separately). For single-block methods we must emit
                // the terminator explicitly here, or non-void GLSL functions
                // fall off the end and return undefined values.
                if (theBlock.Terminator != null)
                    GenerateCodeFor(theBlock.Terminator);
                return;
            }

            // Multiple blocks: written the same way as a kernel's body (for/if/break/
            // continue - ANGLE's D3D11 backend cannot compile a switch/case state machine inside
            // a loop in a vertex shader). Every variable is declared at function scope, so a
            // value defined inside one branch or loop body is visible wherever it is used.
            // The helper-only emitter this replaced read each block's "terminator" from the
            // value enumeration, which never contains it - so every loop and branch in a
            // [NoInlining] helper was flattened into straight-line code.
            HoistDeclarations = true;
            int deferredInsertPosition = Builder.Length;
            GenerateStructuredBody();
            if (VariableBuilder.Length > 0)
                Builder.Insert(deferredInsertPosition, VariableBuilder.ToString());
        }

        /// <summary>
        /// Emits the method's blocks as structured control flow, starting at the entry block.
        /// </summary>
        protected void GenerateStructuredBody()
        {
            if (!SpawnDev.ILGPU.CodeGen.StructuredFlowWriter.TryWrite(Method, new FlowTarget(this)))
                GenerateStateMachine();
        }

        private sealed class FlowTarget : SpawnDev.ILGPU.CodeGen.StructuredFlowTarget
        {
            readonly GLSLCodeGenerator _g;
            public FlowTarget(GLSLCodeGenerator generator) => _g = generator;
            public override StringBuilder Text => _g.Builder;
            public override void Line(string text) => _g.AppendLine(text);
            public override void Indent() => _g.PushIndent();
            public override void Unindent() => _g.PopIndent();
            public override void Block(BasicBlock block) => _g.GenerateBlockCode(block);
            public override void Phis(BasicBlock target, BasicBlock source) => _g.PushPhiValues(target, source);
            public override string Name(Value value) => _g.Load(value).ToString()!;
            public override void Return(ReturnTerminator terminator) => _g.GenerateCode(terminator);
            public override string LoopStart()
            {
                string turn = $"_loop{_g._loopCounter++}";
                // Bounded, by a uniform (int.MaxValue): ANGLE's D3D11 compiler crashes on while (true). See u_loopLimit in WebGLBackend.
                return $"for (int {turn} = 0; {turn} < u_loopLimit; {turn}++) {{";
            }
            public override string NewFlag()
            {
                string flag = $"sc_{_g._flagCounter++}";
                _g.AppendLine($"bool {flag} = false;");
                return flag;
            }
        }

        /// <summary>
        /// Emits the method as a state machine, which runs any control flow graph: a loop over
        /// <c>if (current_block == k) { block k; phi copies; current_block = next; }</c>. Ifs and not a <c>switch</c>: ANGLE's
        /// D3D11 compiler cannot take a switch in a loop of a vertex shader. A block that goes on to a later one gets there in
        /// the same turn of the loop.
        /// </summary>
        private void GenerateStateMachine()
        {
            var index = new Dictionary<BasicBlock, int>();
            foreach (var block in Method.Blocks)
                index[block] = index.Count;
            void Go(BasicBlock target, BasicBlock from)
            {
                PushPhiValues(target, from);
                AppendLine($"current_block = {index[target]};");
            }
            AppendLine($"int current_block = {index[Method.EntryBlock]};");
            AppendLine("for (int _turn = 0; _turn < u_loopLimit; _turn++) {");
            PushIndent();
            foreach (var block in Method.Blocks)
            {
                AppendLine($"if (current_block == {index[block]}) {{");
                PushIndent();
                GenerateBlockCode(block);
                switch (block.Terminator)
                {
                    case ReturnTerminator ret:
                        GenerateCode(ret);
                        break;
                    case UnconditionalBranch jump:
                        Go(jump.Target, block);
                        break;
                    case IfBranch branch:
                        AppendLine($"if ({Load(branch.Condition)}) {{");
                        PushIndent();
                        Go(branch.TrueTarget, block);
                        PopIndent();
                        AppendLine("} else {");
                        PushIndent();
                        Go(branch.FalseTarget, block);
                        PopIndent();
                        AppendLine("}");
                        break;
                    case SwitchBranch select:
                    {
                        var selector = Load(select.Condition);
                        for (int i = 0; i < select.NumCasesWithoutDefault; i++)
                        {
                            AppendLine($"{(i == 0 ? "" : "} else ")}if ({selector} == {i}) {{");
                            PushIndent();
                            Go(select.GetCaseTarget(i), block);
                            PopIndent();
                        }
                        AppendLine(select.NumCasesWithoutDefault == 0 ? "{" : "} else {");
                        PushIndent();
                        Go(select.DefaultBlock, block);
                        PopIndent();
                        AppendLine("}");
                        break;
                    }
                    default:
                        throw new NotSupportedException($"WebGL: terminator {block.Terminator} in the state machine of '{Method.Name}'");
                }
                PopIndent();
                AppendLine("}");
            }
            PopIndent();
            AppendLine("}");
        }

        /// <summary>
        /// Declares a GLSL variable for each allocation: an array when the alloca is an array (or a scalarized
        /// user array with a NewView consumer), otherwise a scalar.
        /// </summary>
        /// <param name="allocas">The allocations to declare.</param>
        /// <param name="addressSpace">The allocations' address space (not used by the GLSL declaration).</param>
        protected void SetupAllocations(AllocaKindInformation allocas, MemoryAddressSpace addressSpace)
        {
            foreach (var allocaInfo in allocas)
            {
                var variable = Allocate(allocaInfo.Alloca);
                var elementType = TypeGenerator[allocaInfo.ElementType];

                // `AllocaKindInformation.IsArray` returns false at N=1 (defined as
                // `ArraySize > 1`). The IR distinguishes scalar locals from
                // single-element arrays via `Alloca.IsArrayAllocation` - GLSL
                // codegen for `LoadArrayElementAddress` always emits `v[idx]`,
                // which is invalid when v is a scalar. Mirrors the WGSL fix in
                // WGSLCodeGenerator.SetupAllocations for `LocalMemory.Allocate<T>(1)`.
                //
                // Additional case: ILGPU IR can scalarize `LocalMemory.Allocate<T>(1)`
                // so that BOTH IsArray and IsArrayAllocation return false (the
                // ArrayLength gets optimized to non-primitive). The signal that
                // distinguishes "user-array, scalarized" from "compiler-scratch
                // scalar" is whether the alloca has a NewView consumer - the
                // former always does (LocalMemory.Allocate returns ArrayView
                // through NewView), the latter doesn't. Declare the user-array
                // case as a 1-element array so downstream LEA + Store/Load
                // preserve array semantics. Without this, GLSL emits a scalar
                // declaration but downstream NewView falls back to a comment-only
                // alias and v_5-style undeclared identifiers cascade.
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
                    AppendLine($"{elementType} {variable.Name}[{allocaInfo.ArraySize}];");
                else
                    AppendLine($"{elementType} {variable.Name};");
            }
        }

        #endregion

        #region Structured Control Flow

        /// <summary>Loop analysis of the method.</summary>
        protected readonly Loops<ReversePostOrder, Forwards> _loops;
        private int _loopCounter;
        private int _flagCounter;

        /// <summary>True when the edge starts the next turn of a loop.</summary>
        private bool IsBackEdge(BasicBlock source, BasicBlock target)
        {
            foreach (var loop in _loops)
                foreach (var header in loop.Headers)
                    if (header == target && loop.Contains(source)) return true;
            return false;
        }

        /// <summary>Emits every non-terminator value of <paramref name="block"/>.</summary>
        /// <param name="block">The block to emit.</param>
        protected void GenerateBlockCode(BasicBlock block)
        {
            // Emit all non-terminator values in the block
            foreach (var value in block)
            {
                if (value.Value is TerminatorValue) continue;
                GenerateCodeFor(value.Value);
            }
        }

        /// <summary>
        /// Assigns every phi of <paramref name="targetBlock"/> its operand for the edge from
        /// <paramref name="sourceBlock"/> as ONE parallel copy (<see cref="PhiParallelCopy"/>): a
        /// loop that rotates or swaps its loop-carried values must not read a phi this edge
        /// already overwrote. Every edge of the control flow comes here.
        /// </summary>
        protected void PushPhiValues(BasicBlock targetBlock, BasicBlock sourceBlock)
        {
            var copies = new List<(Variable Target, Variable Source)>();
            foreach (var value in targetBlock)
            {
                if (value.Value is PhiValue phi)
                {
                    SpawnDev.ILGPU.CodeGen.ChosenAddresses.Refuse(phi, global::ILGPU.Runtime.AcceleratorType.WebGL);
                    var targetVar = Load(phi);
                    for (int i = 0; i < phi.Count; i++)
                    {
                        if (phi.Sources[i] == sourceBlock)
                        {
                            if (!declaredVariables.Contains(targetVar.Name))
                                Declare(targetVar);
                            copies.Add((targetVar, Load(phi[i])));
                        }
                    }
                }
            }
            if (copies.Count == 0)
                return;

            var targets = new string[copies.Count];
            var sources = new Variable[copies.Count];
            var sourceNames = new string[copies.Count];
            for (int i = 0; i < copies.Count; i++)
            {
                targets[i] = copies[i].Target.Name;
                sources[i] = copies[i].Source;
                sourceNames[i] = copies[i].Source.Name;
            }
            var stage = PhiParallelCopy.SourcesToStage(targets, sourceNames);
            var read = new string[copies.Count];
            // A loop's back edge: its integer loop-carried values go through an opaque zero (gl_VertexID >> 31). Apple's Metal
            // shader compiler (through ANGLE) miscompiled a loop of uvec2 accumulators: each iteration also added the previous
            // counter (NoInliningCompressShapedLoopBitExactTest, BrowserStack Apple M4 / M6, 2026-12-15; the translated MSL was
            // faithful, and opaque accumulators fixed it). Integer VECTORS only (the emulated 64-bit values): guarding scalar int
            // counters too hid them from the compiler's loop analysis, and a 250000-iteration loop then ran past Apple's GPU
            // time limit (Loop_RunsPast100000Iterations_KernelAndNoInliningHelper). One OR per carried vector per iteration.
            // Apple only (WebGLBackend.GuardAppleCompiler): it is Apple's compiler bug.
            bool backEdge = Backend.GuardAppleCompiler && IsBackEdge(sourceBlock, targetBlock);
            for (int i = 0; i < copies.Count; i++)
            {
                var target = copies[i].Target;
                read[i] = CastIfNeeded(sources[i], target.Type);
                if (backEdge)
                    read[i] = OpaqueLoopCarried(read[i], target.Type);
                if (stage != null && stage[i])
                {
                    // Staged at the TARGET's type, so the assignment below needs no cast.
                    string temp = $"_phi_copy_{_phiCopyTempCounter++}";
                    AppendLine($"{target.Type} {temp} = {read[i]};");
                    read[i] = temp;
                }
            }
            for (int i = 0; i < copies.Count; i++)
            {
                AppendLine($"{copies[i].Target} = {read[i]};");
                OnPhiCopied(copies[i].Target, sources[i]);
            }
        }

        private int _phiCopyTempCounter;

        /// <summary>
        /// <paramref name="expression"/> ORed with a zero the compiler cannot see, for an integer vector GLSL type (ivecN,
        /// uvecN: the emulated 64-bit values); any other type unchanged. See <see cref="PushPhiValues"/>.
        /// </summary>
        protected static string OpaqueLoopCarried(string expression, string type) => type switch
        {
            "ivec2" or "ivec3" or "ivec4" => $"({expression} | {type}(gl_VertexID >> 31))",
            "uvec2" or "uvec3" or "uvec4" => $"({expression} | {type}(uint(gl_VertexID >> 31)))",
            _ => expression,
        };

        /// <summary>
        /// Called after each phi copy so a derived generator can carry per-variable metadata
        /// (e.g. the kernel's buffer-pointer mappings) from the source to the phi.
        /// </summary>
        protected virtual void OnPhiCopied(Variable target, Variable source) { }

        #endregion

        #region Value Visitors - Dispatch

        /// <summary>
        /// Emits code for one IR value: skips side-effect-free void values, routes throws to
        /// <see cref="GenerateThrow"/>, uses a registered intrinsic generator when one exists, and otherwise
        /// dispatches to the matching <c>GenerateCode</c> overload.
        /// </summary>
        /// <param name="value">The IR value.</param>
        protected void GenerateCodeFor(Value value)
        {
            GenerateCodeForCore(value);
            RoundLowPrecisionResult(value);
        }

        /// <summary>
        /// Rounds the result of an arithmetic operation (or a call / intrinsic) whose type GLSL holds in a float (Half,
        /// bf16, FP8, FP4: all emulated on WebGL) to that type, in place: the managed operators round each result
        /// ((T)((float)a op (float)b)), and without this the value stayed float-exact until a store
        /// (LowPrecisionArithmetic_HalfAndBFloat16_RoundEachResult). The helper libraries are included because the
        /// kernel then has a value of the type (KernelUsesEmulatedTypes).
        /// </summary>
        private void RoundLowPrecisionResult(Value value)
        {
            if (value is not (ArithmeticValue or MethodCall))
                return;
            string? roundTrip = value.BasicValueType switch
            {
                BasicValueType.Float16 => "_f16_to_f32(_f32_to_f16({0}))",
                BasicValueType.BFloat16 => "_bf16_to_f32(_f32_to_bf16({0}))",
                BasicValueType.Float8E4M3 => "_e4m3_to_f32(_f32_to_e4m3({0}))",
                BasicValueType.Float8E5M2 => "_e5m2_to_f32(_f32_to_e5m2({0}))",
                BasicValueType.Float4E2M1 => "_e2m1_to_f32(_f32_to_e2m1({0}))",
                _ => null,
            };
            if (roundTrip is null)
                return;
            var target = Load(value);
            AppendLine($"{target} = {string.Format(System.Globalization.CultureInfo.InvariantCulture, roundTrip, target)};");
        }

        private void GenerateCodeForCore(Value value)
        {
            // Every value, void or not, goes to the switch below, which generates it, names it as needing no code, or
            // throws. There is no void-value skip here: the one this had (every void value except terminators, stores,
            // barriers, calls and inline PTX) was the same hole as the default below in another form, a dropped node
            // with an effect compiling to a shader without it. The void values that need no code are explicit cases.
            if (WebGLBackend.VerboseLogging) WebGLBackend.Log($"[GLSL] Generating code for: {value.GetType().FullName} - {value}");

            if (value.GetType().Name.Contains("Throw"))
            {
                GenerateThrow(value);
                return;
            }

            if (ImplementationProvider.TryGetCodeGenerator(value, out var intrinsicCodeGenerator))
            {
                intrinsicCodeGenerator(Backend, this, value);
                return;
            }

            switch (value)
            {
                case global::ILGPU.IR.Values.Parameter p: GenerateCode(p); break;
                case global::ILGPU.IR.Values.MethodCall v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.BinaryArithmeticValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.UnaryArithmeticValue v: GenerateUnOp(v); break;
                case global::ILGPU.IR.Values.TernaryArithmeticValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.CompareValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.ConvertValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.Load v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.Store v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.LoadElementAddress v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.LoadArrayElementAddress v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.NewArray v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GetArrayLength v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.LoadFieldAddress v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.Alloca v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.NewView v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.PrimitiveValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.NullValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.StringValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.PhiValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.StructureValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GetField v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.SetField v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GridIndexValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GroupIndexValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GridDimensionValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GroupDimensionValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.WarpSizeValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.LaneIdxValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.ReturnTerminator v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.UnconditionalBranch v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.IfBranch v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.SwitchBranch v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.IntAsPointerCast v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.PointerAsIntCast v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.PointerCast v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.AddressSpaceCast v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.FloatAsIntCast v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.IntAsFloatCast v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GenericAtomic v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.AtomicCAS v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.MemoryBarrier v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.Barrier v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.PredicateBarrier v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.Broadcast v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.WarpShuffle v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.SubWarpShuffle v: GenerateCode(v); break;
                // Void values that need no code: a debug assertion and a kernel output write (printf-style) have no
                // effect on any value, and WebGL implements neither (their handlers emit nothing).
                case global::ILGPU.IR.Values.DebugAssertOperation v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.WriteToOutput v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.Predicate v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.DynamicMemoryLengthValue v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.GetViewLength v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.AlignTo v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.AsAligned v: GenerateCode(v); break;
                case global::ILGPU.IR.Values.LanguageEmitValue v: GenerateCode(v); break;
                // An in-kernel sub view (view.SubView(o, n)) needs no code of its own: it has no GLSL variable, every
                // consumer resolves through it (LoadElementAddress adds its offset at the element address, the view
                // resolvers walk it to its parameter), and the IR builder folds its length to its Length operand.
                case global::ILGPU.IR.Values.SubViewValue: break;
                default:
                    // An IR value with no code here must never compile: this wrote a "// Unhandled value type" comment,
                    // and the shader computed without the value (or named an undeclared identifier). WebGPU and Wasm throw
                    // the same way. An in-kernel ArrayView.Cast (ViewCast) lands here: WebGL does not implement it.
                    throw new NotSupportedException(
                        $"WebGL backend: unhandled IR value type '{value.GetType().Name}' (IR type {value.Type}, value {value}) " +
                        $"in method '{Method?.Name ?? "unknown"}'. " +
                        $"This IR node type must be implemented or added as an explicit case.");
            }
        }

        #endregion

        #region Value Visitors - Implementation

        /// <summary>Parameters need no code in the body; emits nothing.</summary>
        /// <param name="parameter">The IR parameter.</param>
        public virtual void GenerateCode(Parameter parameter) { }

        /// <summary>
        /// Emits a binary arithmetic operation. Emulated f64 operands use the <c>f64_*</c> library helpers;
        /// other operands use GLSL operators or builtins.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(BinaryArithmeticValue value)
        {
            var target = Load(value);
            var left = Load(value.Left);
            var right = Load(value.Right);
            Declare(target);

            // emu_f64 dispatch - the base path serves [NoInlining] helper functions, where
            // `double + double` otherwise came out component-wise (vec2 +, min(vec2, vec2)). Runs
            // FIRST: the Min/Max branch below would otherwise catch emulated operands.
            {
                string lt = TypeGenerator[value.Left.Type], rt = TypeGenerator[value.Right.Type];
                bool emuF64 = Backend.IsF64Type(lt) || Backend.IsF64Type(rt);
                string? emulF64Func = !emuF64 ? null : value.Kind switch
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
                // Emulated 64-bit integer Min/Max: GLSL min()/max() on uvec2 are per word.
                if (Backend.EnableI64Emulation && (lt == "uvec2" || rt == "uvec2")
                    && (value.Kind == BinaryArithmeticKind.Min || value.Kind == BinaryArithmeticKind.Max))
                {
                    string fn = (value.IsUnsigned ? "u64_" : "i64_") + (value.Kind == BinaryArithmeticKind.Min ? "min" : "max");
                    AppendLine($"{target} = {fn}({left}, {right});");
                    return;
                }
                // Emulated 64-bit integer Div/Rem: `/` and `%` on uvec2 divide the two words independently.
                if (Backend.EnableI64Emulation && (lt == "uvec2" || rt == "uvec2")
                    && (value.Kind == BinaryArithmeticKind.Div || value.Kind == BinaryArithmeticKind.Rem))
                {
                    string fn = (value.IsUnsigned ? "u64_" : "i64_") + (value.Kind == BinaryArithmeticKind.Div ? "div" : "rem");
                    AppendLine($"{target} = {fn}({left}, {right});");
                    return;
                }
            }
            string leftType = TypeGenerator[value.Left.Type];
            bool leftIsEmuI64 = Backend.EnableI64Emulation
                && (leftType == "uvec2" && value.Left.BasicValueType == BasicValueType.Int64);
            if (leftIsEmuI64
                && (value.Kind == BinaryArithmeticKind.Shl || value.Kind == BinaryArithmeticKind.Shr))
            {
                string shiftFn = value.Kind == BinaryArithmeticKind.Shl
                    ? "i64_shl"
                    : (value.IsUnsigned ? "u64_shr" : "i64_shr");
                AppendLine($"{target} = {ConstantEmulatedShiftOrCall(shiftFn, left.ToString(), value.Right, right.ToString())};");
                return;
            }

            // Float remainder
            if (value.Kind == BinaryArithmeticKind.Rem && TypeGenerator[value.Left.Type].StartsWith("float"))
            {
                // C# float % truncates (fmod): -7.5f % 2f == -1.5f. floor() gave the floored modulo (0.5).
                AppendLine($"{target} = {left} - {right} * trunc({left} / {right});");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.Min || value.Kind == BinaryArithmeticKind.Max)
            {
                string func = value.Kind == BinaryArithmeticKind.Min ? "min" : "max";
                // the integers of the IR are int, unsigned ones as well
                AppendLine(value.IsUnsigned && value.BasicValueType.IsInt()
                    ? $"{target} = {target.Type}({func}(uint({left}), uint({right})));"
                    : $"{target} = {func}({left}, {right});");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.PowF)
            {
                // GLSL `pow(x, y)` is undefined for x < 0; ANGLE emits it as
                // `exp(y * log(x))` and `log(negative_x)` is NaN. For LayerNorm's variance
                // step `(x - mean)^2`, half the inputs are negative — every NaN cascades
                // through ReduceMean -> Sqrt -> Mul -> Add to produce NaN logits.
                //
                // Two-tier fix:
                // (a) Static const detection: if the exponent is a literal PrimitiveValue
                //     non-negative integer (0..8), expand to repeated multiplication.
                //     Cheapest path. (rc.12 fix)
                // (b) Runtime-safe wrapper: when (a) doesn't catch (e.g., exponent loaded
                //     from an ONNX initializer ArrayView — DistilBERT LayerNorm), emit
                //     a runtime branch that handles negative base for integer exponents.
                //     Surfaced 2026-05-04 by Data's WebGL DistilBERT first-divergent at
                //     node 10 Pow: ONNX exponent comes via Load(initializer_buffer) so
                //     value.Right.Resolve() is the Load node, not PrimitiveValue, and (a)
                //     falls through. (rc.21+ fix)
                if (value.Right.Resolve() is PrimitiveValue pv)
                {
                    float pf = pv.BasicValueType == BasicValueType.Float32 || pv.BasicValueType == BasicValueType.Float16
                        ? pv.Float32Value
                        : (pv.BasicValueType == BasicValueType.Float64 ? (float)pv.Float64Value : float.NaN);
                    if (!float.IsNaN(pf) && pf >= 0f && pf <= 8f && pf == (int)pf)
                    {
                        int n = (int)pf;
                        if (n == 0) { AppendLine($"{target} = 1.0;"); return; }
                        if (n == 1) { AppendLine($"{target} = {left};"); return; }
                        var sb = new StringBuilder();
                        sb.Append(left);
                        for (int i = 1; i < n; i++) sb.Append(" * ").Append(left);
                        AppendLine($"{target} = {sb};");
                        return;
                    }
                }
                // Runtime-safe Pow: handles negative base for integer-ish exponents
                // without NaN. For x >= 0, native pow is correct. For x < 0:
                //   - integer exponent: pow(abs(x), y) with sign correction for odd y
                //   - non-integer exponent (mathematically undefined for negative base):
                //     return pow(abs(x), y), at least finite — caller's choice of input
                //     was already invalid.
                // Unless MathMode.Fast: _f32_pow, .NET's special cases (a negative base with a fractional exponent is NaN,
                // NaN / infinity / zero rules) around GLSL pow (GLSLEmulationLibrary.F32PowAtan2Functions).
                if (CorrectlyRoundedF32 && target.Type == "float")
                {
                    AppendLine($"{target} = _f32_pow({left}, {right});");
                    return;
                }
                AppendLine($"{target} = ({left} >= 0.0 ? pow({left}, {right}) : pow(abs({left}), {right}) * (mod({right}, 2.0) >= 1.0 ? -1.0 : 1.0));");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.Atan2F)
            {
                // Unless MathMode.Fast: _f32_atan2, .NET's special cases around GLSL atan(y, x) (GLSL leaves x == 0 and the
                // infinities undefined; D3D gave pi/4 for a NaN)
                AppendLine(CorrectlyRoundedF32 && target.Type == "float" ? $"{target} = _f32_atan2({left}, {right});" : $"{target} = atan({left}, {right});");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.BinaryLogF)
            {
                // log_base(x) = log(x) / log(base)
                AppendLine($"{target} = {BinaryLogExpression(value, left.ToString(), right.ToString())};");
                return;
            }

            if (value.Kind == BinaryArithmeticKind.CopySignF)
            {
                // Sign BIT of y: abs(x) * sign(y) zeroed the result for y == 0 and dropped -0.0.
                AppendLine($"{target} = {CopySignExpression(left.ToString(), right.ToString())};");
                return;
            }

            // Emulated 64-bit shift/add/sub/mul dispatch — closes
            // Tests23_I64Shift_InHelper_NoCodegenError on WebGL (mirrors WGSL local.8 fix
            // `WGSLCodeGenerator.GenerateBinOp`). Pre-fix GLSL emitted `uvec2 = uvec2 >> int`
            // which performs COMPONENT-WISE shift (`(a.x >> shift, a.y >> shift)`) — losing
            // the carry from hi to lo. For input 0x1234567890ABCDEF >> 8 the GLSL produced
            // 0x0090ABCD (just `0x90ABCDEF >> 8`) instead of 0x7890ABCD.
            //
            // Bug #5 (2026-09-22): this method (the fallback path GLSLFunctionGenerator uses
            // for standalone NoInlining helper functions — GLSLKernelFunctionGenerator has its
            // own override with a correct full i64 dispatch table) only special-cased Shl/Shr
            // here; Add and Sub fell all the way through to the native `+`/`-` operators below.
            // `uvec2 + uvec2` is GLSL's built-in COMPONENT-WISE addition (`a.x+b.x, a.y+b.y`
            // independently) with NO carry from the lo word's overflow into the hi word - wrong
            // for our lo/hi emulated-64-bit representation whenever the lo addition overflows.
            // A Blake2b-G-shaped NoInlining helper (SpawnDev.ILGPU.Crypto.Blake2b.G) called
            // repeatedly produced a result wrong by exactly one bit at the lo/hi boundary,
            // reproducing identically in a hand-written raw-GLSL harness completely outside
            // ILGPU (root-caused via NoInliningBlakeShapedTripleCallTest): correct for small
            // values (the lo addition never overflows on the very first call), silently wrong
            // once accumulated mixing grows a word past 2^32 in the lo word specifically. Mul is
            // the same class of bug (`uvec2 * uvec2` is component-wise, not a real 64-bit
            // multiply) and is fixed alongside Add/Sub even though no failing test hit it yet -
            // it is exactly as wrong for the same reason. And/Or/Xor are NOT touched: those are
            // genuinely bitwise-independent per word, so the native component-wise operators
            // already give the correct 64-bit result.
            if (leftIsEmuI64 && value.Kind is BinaryArithmeticKind.Add or BinaryArithmeticKind.Sub or BinaryArithmeticKind.Mul)
            {
                // both operands widened from 32 bits: a 32 x 32 -> 64 multiply
                if (TryWideningMultiplyExpr(value) is string wideningMultiply)
                {
                    AppendLine($"{target} = {wideningMultiply};");
                    return;
                }
                string emulFn = value.Kind switch
                {
                    BinaryArithmeticKind.Add => "i64_add",
                    BinaryArithmeticKind.Sub => "i64_sub",
                    _ => value.IsUnsigned ? "u64_mul" : "i64_mul",
                };
                AppendLine($"{target} = {emulFn}({left}, {right});");
                return;
            }

            // Check if this is a boolean operation. GLSL requires logical operators
            // (&&, ||) for booleans, not bitwise (&, |).
            // The target variable's Type is set from TypeGenerator[value.Type] in Allocate().
            bool isBoolOp = target.Type == "bool";

            string op = value.Kind switch
            {
                BinaryArithmeticKind.Add => "+",
                BinaryArithmeticKind.Sub => "-",
                BinaryArithmeticKind.Mul => "*",
                BinaryArithmeticKind.Div => "/",
                BinaryArithmeticKind.And => isBoolOp ? "&&" : "&",
                BinaryArithmeticKind.Or => isBoolOp ? "||" : "|",
                // GLSL has no `^` on bool: XOR of two bools is `!=`
                BinaryArithmeticKind.Xor => isBoolOp ? "!=" : "^",
                BinaryArithmeticKind.Shl => "<<",
                BinaryArithmeticKind.Shr => ">>",
                BinaryArithmeticKind.Rem => "%",
                _ => "+"
            };

            // GLSL ES 3.0 requires explicit casts — no implicit int<->float conversion.
            // Cast operands to match the target type when they differ.
            string leftExpr = CastIfNeeded(left, target.Type);
            string rightExpr = CastIfNeeded(right, target.Type);

            // For unsigned int Shl/Shr/Div/Rem on Int32, GLSL ES 3.0's signed-int
            // operators give wrong results when the high bit is set. ILGPU stores
            // uint as Int32 with `IsUnsigned` flag on the BinaryArithmeticValue.
            // Cast through uint and back to int/uint (bit pattern preserved).
            //
            // - Shr: i32 >> u32 is arithmetic shift — sign-extends a high-bit-set
            //   uint operand. Tuvok's libopus `0x80000000u >> 15` gave 0xFFFF0000
            //   instead of 0x00010000 (parallel WGSL fix landed in rc.12).
            // - Shl into the sign bit can trigger ANGLE inconsistency; uint shift
            //   has well-defined wraparound semantics.
            // - Div / Rem on i32 with high-bit-set operand uses signed div/rem; for
            //   `0x80000000u / 6u` the signed result is 0xEAAAAAAB (wrong) instead
            //   of 0x15555555 (unsigned). Tuvok's `OpusRangeDecoderGpu_DecodeUint_*`
            //   surfaced this on WebGL 2026-05-04.
            bool isInt32 = value.Left.BasicValueType == BasicValueType.Int32;
            bool isIntTargetType = target.Type == "int" || target.Type == "uint";
            bool isShlOrShr = value.Kind == BinaryArithmeticKind.Shl
                || value.Kind == BinaryArithmeticKind.Shr;
            bool isDivOrRem = value.Kind == BinaryArithmeticKind.Div
                || value.Kind == BinaryArithmeticKind.Rem;
            // An integer division or remainder by a CONSTANT zero (a branch the kernel never takes at run time, e.g.
            // SpawnDev.Codecs VorbisResidueAccumulateGpu's lookup-type-1 loop called with quantvals = 0) is undefined in
            // GLSL, and the D3D compiler behind ANGLE acted on it at compile time: the shader stored NOTHING (its transform
            // feedback came back empty, every element kept its old value, no error). Emit WGSL's defined result instead
            // (x / 0 = x, x % 0 = 0) and never the division. A divisor that is zero only at run time is unaffected.
            if (isDivOrRem && isIntTargetType && IsConstantZero(value.Right))
            {
                AppendLine($"{target} = {(value.Kind == BinaryArithmeticKind.Div ? leftExpr : $"{target.Type}(0)")}; // {op} by constant 0");
                return;
            }
            if (isInt32 && isIntTargetType && (
                    (value.IsUnsigned && (isShlOrShr || isDivOrRem))
                    || value.Kind == BinaryArithmeticKind.Shl))
            {
                // Wrap to target type; for `int` cast back, for `uint` no cast.
                if (target.Type == "int")
                    AppendLine($"{target} = int(uint({leftExpr}) {op} uint({rightExpr}));");
                else
                    AppendLine($"{target} = uint({leftExpr}) {op} uint({rightExpr});");
            }
            else if (value.Kind == BinaryArithmeticKind.Rem && target.Type == "int" && !value.IsUnsigned)
                AppendLine($"{target} = {SignedRemainder(leftExpr, rightExpr)};");
            else if (value.Kind == BinaryArithmeticKind.Mul && target.Type == "float"
                && !Backend.Context.Properties.FloatingPointContraction)
            {
            // ⚠️ ANGLE's D3D compiler contracts a * b + c into one mad (rounding once), and GLSL ES 3.0 has no
            // `precise`: FloatContraction_PlainMulAdd failed 1024 of 1024 on WebGL (2026-11-08). OR-ing the product's bits
            // with a zero the compiler cannot prove (gl_VertexID >> 31: the vertex shader's id is never negative) makes the
            // rounded product opaque, so it is never fused. Skipped when the context opts in to contraction.
                AppendLine($"{target} = uintBitsToFloat(floatBitsToUint({leftExpr} * {rightExpr}) | uint(gl_VertexID >> 31));");
            }
            else if (value.Kind == BinaryArithmeticKind.Div && target.Type == "float" && CorrectlyRoundedF32
                && TypeGenerator[value.Left.Type] == "float" && TypeGenerator[value.Right.Type] == "float")
            {
                // correctly rounded, as .NET (GLSL ES allows 2.5 ulp; GLSLEmulationLibrary.F32CorrectlyRoundedFunctions)
                AppendLine($"{target} = _f32_div_rn({leftExpr}, {rightExpr});");
            }
            else
            {
                AppendLine($"{target} = {leftExpr} {op} {rightExpr};");
            }
        }

        /// <summary>
        /// True unless the context runs <see cref="MathMode.Fast"/>: f32 `/` and sqrt are emitted as the correctly
        /// rounded _f32_div_rn / _f32_sqrt_rn (GLSLEmulationLibrary.F32CorrectlyRoundedFunctions).
        /// </summary>
        protected bool CorrectlyRoundedF32 => Backend.Context.Properties.MathMode < MathMode.Fast;

        /// <summary>The f32 sin / cos / tan to emit: the accurate one (EmulationLibrary.F32TrigFunctions) unless MathMode.Fast.</summary>
        protected string TrigFunction(string name) => CorrectlyRoundedF32 ? "_f32_" + name : name;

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

        /// <summary>
        /// C#'s signed remainder, which has the sign of the dividend. GLSL ES leaves <c>%</c> undefined when an operand is negative (section 5.9): ANGLE writes
        /// HLSL's truncated one on Direct3D and SPIR-V's modulo, with the sign of the divisor, on Vulkan (Chrome on Android and Linux).
        /// </summary>
        protected static string SignedRemainder(string left, string right) => $"{left} - ({left} / {right}) * {right}";

        /// <summary>True when <paramref name="value"/> is an integer constant zero.</summary>
        protected static bool IsConstantZero(Value value) =>
            value.Resolve() is PrimitiveValue pv && pv.BasicValueType is BasicValueType.Int8 or BasicValueType.Int16
                or BasicValueType.Int32 or BasicValueType.Int64 && pv.RawValue == 0;

        /// <summary>Emits a unary arithmetic operation (delegates to <c>GenerateUnOp</c>).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(UnaryArithmeticValue value) => GenerateUnOp(value);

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

            var operandType = TypeGenerator[value.Value.Type];
            if (Backend.EnableI64Emulation && (operandType == "uvec2") && value.Kind == UnaryArithmeticKind.Neg)
            {
                AppendLine($"{target} = i64_neg({operand});");
                return;
            }

            bool isEmuF64 = Backend.IsF64Type(operandType);
            // Emulated f64: the builtins below work per COMPONENT of the (hi, lo[, ...]) vector,
            // which is only right for Neg. Abs of hi = 12345679, lo = -0.25 gave 12345679.25.
            if (Backend.EnableF64Emulation && isEmuF64)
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
            if (Backend.EnableI64Emulation && operandType == "uvec2" && value.Kind == UnaryArithmeticKind.Abs)
            {
                AppendLine($"{target} = i64_abs({operand});");
                return;
            }

            // Emulated emu_f64 source needs different intrinsic codegen for IsNaN
            // / IsInfinity: GLSL `isnan` / `isinf` operate on `float` only, not on
            // `vec2`. Route to f64_is_nan / f64_is_inf helpers from
            // GLSLEmulationLibrary which check the high f32 lane. Pass the result
            // through CastIfNeeded (same path the f32 IsNaN/IsInf emission uses)
            // so a bool target type is handled correctly - emitting
            // `bool_target = (int)` directly trips "cannot convert from 'int' to
            // 'bool'" GLSL parser errors.
            if (Backend.EnableF64Emulation && isEmuF64)
            {
                // f64 IsNaN/IsInf return bool. Emit a bool expression and only
                // wrap with the int-ternary when the IR target type is numeric -
                // GLSL ES 3.0 forbids implicit bool↔int conversion.
                string? f64Bool = value.Kind switch
                {
                    UnaryArithmeticKind.IsNaNF => $"f64_is_nan({operand})",
                    UnaryArithmeticKind.IsInfF => $"f64_is_inf({operand})",
                    UnaryArithmeticKind.IsFinF => $"(!f64_is_nan({operand}) && !f64_is_inf({operand}))",
                    _ => null
                };
                if (f64Bool != null)
                {
                    if (target.Type == "bool")
                        AppendLine($"{target} = {f64Bool};");
                    else
                        AppendLine($"{target} = ({f64Bool}) ? {target.Type}(1) : {target.Type}(0);");
                    return;
                }
            }

            // The same for f32: a bool target takes the bool expression itself. `v = (isnan(x) ? 1 : 0)` into a bool
            // variable did not compile ("cannot convert from 'int' to 'bool'"; float.IsNaN in IntrinsicMath.Accurate.Atan2,
            // 2026-12-13).
            if (target.Type == "bool")
            {
                string? f32Bool = value.Kind switch
                {
                    // bit tests: the D3D compiler behind ANGLE may fold isnan(x) / x != x away
                    UnaryArithmeticKind.IsNaNF => $"((floatBitsToUint({operand}) & 0x7FFFFFFFu) > 0x7F800000u)",
                    UnaryArithmeticKind.IsInfF => $"((floatBitsToUint({operand}) & 0x7FFFFFFFu) == 0x7F800000u)",
                    UnaryArithmeticKind.IsFinF => $"((floatBitsToUint({operand}) & 0x7F800000u) != 0x7F800000u)",
                    _ => null
                };
                if (f32Bool != null)
                {
                    AppendLine($"{target} = {f32Bool};");
                    return;
                }
            }

            string result = value.Kind switch
            {
                UnaryArithmeticKind.Neg => $"-{operand}",
                UnaryArithmeticKind.Not => TypeGenerator[value.Value.Type] == "bool" ? $"!{operand}" : $"~{operand}",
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
                UnaryArithmeticKind.SqrtF => TypeGenerator[value.Value.Type] == "float" && CorrectlyRoundedF32 ? $"_f32_sqrt_rn({operand})" : $"sqrt({operand})",
                UnaryArithmeticKind.RsqrtF => $"inversesqrt({operand})",
                // the IR turns `1f / x` into RcpF: the same correctly rounded division as `a / b` (GLSL's own was 1 ulp off for 14 %
                // of random x on an RTX 4070, and Apple's compiler rewrote 1 / x < 0 to x < 0, false for -0; 2026-12-16)
                UnaryArithmeticKind.RcpF => TypeGenerator[value.Value.Type] == "float" && CorrectlyRoundedF32 ? $"_f32_div_rn(1.0, {operand})" : $"1.0 / {operand}",
                UnaryArithmeticKind.FloorF => $"floor({OpaqueFloat(operand.ToString())})",
                UnaryArithmeticKind.CeilingF => $"ceil({OpaqueFloat(operand.ToString())})",
                UnaryArithmeticKind.IsNaNF => $"(((floatBitsToUint({operand}) & 0x7FFFFFFFu) > 0x7F800000u) ? 1 : 0)",
                UnaryArithmeticKind.IsInfF => $"(((floatBitsToUint({operand}) & 0x7FFFFFFFu) == 0x7F800000u) ? 1 : 0)",
                UnaryArithmeticKind.IsFinF => $"(((floatBitsToUint({operand}) & 0x7F800000u) != 0x7F800000u) ? 1 : 0)",
                UnaryArithmeticKind.Log10F => AccurateLog10(value, operand, $"(log({operand}) / log(10.0))"),
                // PopC: Hamming weight via Kernighan's algorithm — not available in all WebGL2 vertex shader implementations
                UnaryArithmeticKind.PopC => EmitPopC(target, operand),
                // CLZ: count leading zeros via binary search
                UnaryArithmeticKind.CLZ => EmitCLZ(target, operand),
                // CTZ: count trailing zeros via binary search 
                UnaryArithmeticKind.CTZ => EmitCTZ(target, operand),
                // A kind with no mapping must never compile: this used to write a comment and copy the operand (every
                // kind of UnaryArithmeticKind is mapped above today; a new one fails here until it is).
                _ => throw new NotSupportedException(
                    $"WebGL backend: unhandled unary arithmetic kind '{value.Kind}' (IR type {value.Type}, value {value}) " +
                    $"in method '{Method?.Name ?? "unknown"}'.")
            };

            if (result == null)
            {
                // Multi-line emission (PopC/CLZ/CTZ) already assigned target directly
                return;
            }

            // GLSL ES 3.0: cast result to target type if needed
            string castResult = CastIfNeeded(result, target.Type);
            AppendLine($"{target} = {castResult};");
        }

        /// <summary>A comparison of two float scalars that is right for NaN, or null if GLSL's operator is. GLSL has no <c>|</c> for bools.</summary>
        internal static string? NaNSafeCompare(CompareValue value, string left, string right, string op) =>
            FloatCompares.Write(value, left, right, IsNaN(left), IsNaN(right), op, "||");

        /// <summary>NaN is what lies above infinity, without the sign. <c>isnan(x)</c> and <c>x != x</c> may be folded away.</summary>
        private static string IsNaN(string operand) => $"((floatBitsToUint({operand}) & 0x7FFFFFFFu) > 0x7F800000u)";

        /// <summary>True for an emulated 64-bit integer: a <c>uvec2</c> of its low and its high word.</summary>
        private static bool Is64BitPair(Variable operand) => operand.Type == "uvec2";

        /// <summary>
        /// Emits PopCount (Hamming weight) using the parallel bit-count algorithm.
        /// bitCount/popcount is not reliably available in WebGL2 ANGLE vertex shaders.
        /// </summary>
        private string EmitPopC(Variable target, Variable operand)
        {
            // Parallel bit-count (Hamming weight) — works entirely with int math
            var tmp = $"_popc_{operand}";
            // a scope of its own: the kernel can count the bits of the same value again
            AppendLine("{");
            PushIndent();
            // a 64-bit value: the counts of its two words
            string[] words = Is64BitPair(operand) ? new[] { $"{operand}.x", $"{operand}.y" } : new[] { operand.ToString() };
            AppendLine($"int {tmp} = 0;");
            for (int i = 0; i < words.Length; i++)
            {
                AppendLine($"{tmp} = int({words[i]});");
                AppendLine($"{tmp} = {tmp} - (({tmp} >> 1) & 0x55555555);");
                AppendLine($"{tmp} = ({tmp} & 0x33333333) + (({tmp} >> 2) & 0x33333333);");
                AppendLine($"{tmp} = ({tmp} + ({tmp} >> 4)) & 0x0F0F0F0F;");
                AppendLine($"{tmp} = {tmp} + ({tmp} >> 8);");
                AppendLine($"{tmp} = {tmp} + ({tmp} >> 16);");
                AppendLine($"{target} = {(i == 0 ? "" : $"{target} + ")}({tmp} & 0x3F);");
            }
            PopIndent();
            AppendLine("}");
            return null; // Signal that we already assigned target
        }

        /// <summary>
        /// Emits count-leading-zeros using a binary search approach.
        /// findMSB is not reliably available in WebGL2 ANGLE vertex shaders.
        /// </summary>
        private string EmitCLZ(Variable target, Variable operand)
        {
            var tmp = $"_clz_{operand}";
            var n = $"_clzn_{operand}";
            // a scope of its own: the kernel can count the bits of the same value again
            AppendLine("{");
            PushIndent();
            // a 64-bit value: the high word, or 32 and the low word if that is 0
            AppendLine(Is64BitPair(operand)
                ? $"int {tmp} = int({operand}.y != 0u ? {operand}.y : {operand}.x);"
                : $"int {tmp} = int({operand});");
            AppendLine($"int {n} = 32;");
            AppendLine($"if ({tmp} != 0) {{");
            AppendLine($"  {n} = 0;");
            AppendLine($"  if (({tmp} & 0xFFFF0000) == 0) {{ {n} += 16; {tmp} <<= 16; }}");
            AppendLine($"  if (({tmp} & 0xFF000000) == 0) {{ {n} += 8; {tmp} <<= 8; }}");
            AppendLine($"  if (({tmp} & 0xF0000000) == 0) {{ {n} += 4; {tmp} <<= 4; }}");
            AppendLine($"  if (({tmp} & 0xC0000000) == 0) {{ {n} += 2; {tmp} <<= 2; }}");
            AppendLine($"  if (({tmp} & 0x80000000) == 0) {{ {n} += 1; }}");
            AppendLine($"}}");
            AppendLine(Is64BitPair(operand) ? $"{target} = {n} + ({operand}.y != 0u ? 0 : 32);" : $"{target} = {n};");
            PopIndent();
            AppendLine("}");
            return null; // Signal that we already assigned target
        }

        /// <summary>
        /// Emits count-trailing-zeros using a binary search approach.
        /// findLSB is not reliably available in WebGL2 ANGLE vertex shaders.
        /// </summary>
        private string EmitCTZ(Variable target, Variable operand)
        {
            var tmp = $"_ctz_{operand}";
            var n = $"_ctzn_{operand}";
            // a scope of its own: the kernel can count the bits of the same value again
            AppendLine("{");
            PushIndent();
            // a 64-bit value: the low word, or 32 and the high word if that is 0
            AppendLine(Is64BitPair(operand)
                ? $"int {tmp} = int({operand}.x != 0u ? {operand}.x : {operand}.y);"
                : $"int {tmp} = int({operand});");
            AppendLine($"int {n} = 32;");
            AppendLine($"if ({tmp} != 0) {{");
            AppendLine($"  {n} = 0;");
            AppendLine($"  if (({tmp} & 0x0000FFFF) == 0) {{ {n} += 16; {tmp} >>= 16; }}");
            AppendLine($"  if (({tmp} & 0x000000FF) == 0) {{ {n} += 8; {tmp} >>= 8; }}");
            AppendLine($"  if (({tmp} & 0x0000000F) == 0) {{ {n} += 4; {tmp} >>= 4; }}");
            AppendLine($"  if (({tmp} & 0x00000003) == 0) {{ {n} += 2; {tmp} >>= 2; }}");
            AppendLine($"  if (({tmp} & 0x00000001) == 0) {{ {n} += 1; }}");
            AppendLine($"}}");
            AppendLine(Is64BitPair(operand) ? $"{target} = {n} + ({operand}.x != 0u ? 0 : 32);" : $"{target} = {n};");
            PopIndent();
            AppendLine("}");
            return null; // Signal that we already assigned target
        }

        /// <summary>Emits a ternary arithmetic value (multiply-add) as <c>(a * b + c)</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(TernaryArithmeticValue value)
        {
            var target = Load(value);
            var first = Load(value.First);
            var second = Load(value.Second);
            var third = Load(value.Third);
            Declare(target);
            // Emulated double: the f64 helpers (the vector expression below would work per component). MultiplyAdd
            // rounds once (exact in the Ieee mode); MultiplyAddEstimate may round twice.
            if (Backend.IsF64Type(TypeGenerator[value.First.Type]))
            {
                AppendLine(value.Kind == TernaryArithmeticKind.MultiplyAdd
                    ? $"{target} = f64_fma({first}, {second}, {third});"
                    : $"{target} = f64_add(f64_mul({first}, {second}), {third});");
                return;
            }
            // GLSL ES 3.0 has no fma() — emulate with a*b+c
            AppendLine($"{target} = ({first} * {second} + {third});");
        }

        /// <summary>
        /// Returns the emulation-library function for a compare of two emulated 64-bit integers (uvec2 lo/hi).
        /// ILGPU's IR has no UInt64 type: <c>ulong</c> compares are Int64 compares flagged
        /// <see cref="CompareValue.IsUnsignedOrUnordered"/>, so that flag picks <c>u64_*</c> over the signed
        /// <c>i64_*</c> (signed, <c>err &lt; ulong.MaxValue</c> is <c>err &lt; -1</c>, always false).
        /// </summary>
        /// <param name="value">The compare.</param>
        /// <returns>The GLSL function name.</returns>
        protected static string EmulatedI64CompareFunction(CompareValue value)
        {
            bool u = value.IsUnsignedOrUnordered;
            return value.Kind switch
            {
                CompareKind.LessThan => u ? "u64_lt" : "i64_lt",
                CompareKind.LessEqual => u ? "u64_le" : "i64_le",
                CompareKind.GreaterThan => u ? "u64_gt" : "i64_gt",
                CompareKind.GreaterEqual => u ? "u64_ge" : "i64_ge",
                CompareKind.NotEqual => "i64_ne",
                _ => "i64_eq",
            };
        }

        /// <summary>
        /// Emits a comparison. Emulated f64 operands go through the <c>f64_lt</c>/<c>f64_eq</c>/... helpers, scalar
        /// floats get explicit NaN handling for unordered and equality compares, and unsigned integer compares
        /// cast both sides to <c>uint</c>.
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

            // f32 NaN safety - mirror of GLSLKernelFunctionGenerator override.
            // Helper functions go through this base path so the same Nan-OR
            // / Equal-NaN-guard treatment is required here.
            string leftType = TypeGenerator[value.Left.Type];
            string rightType = TypeGenerator[value.Right.Type];

            // emu_f64 in GLSL: vec2 (Dekker) or vec4 (Ozaki). Raw == returns
            // vec2/vec4 of bool which can't be assigned to bool. Route through
            // f64_xx helpers same as the kernel function generator.
            bool isEmulatedF64 = (Backend.IsF64Type(leftType) || Backend.IsF64Type(rightType))
                && value.Left.BasicValueType == BasicValueType.Float64;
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
                    if (value.IsUnsignedOrUnordered && value.Kind != CompareKind.NotEqual)
                        AppendLine($"{target} = (f64_is_nan({left}) || f64_is_nan({right})) || {f}({left}, {right});");
                    else
                        AppendLine($"{target} = {f}({left}, {right});");
                    return;
                }
            }

            // Emulated 64-bit integers are uvec2: `<` on a uvec2 is not GLSL, and `==` must agree with the kernel path.
            if (Backend.EnableI64Emulation && (leftType == "uvec2" || rightType == "uvec2"))
            {
                AppendLine($"{target} = {EmulatedI64CompareFunction(value)}({left}, {right});");
                return;
            }

            bool isFloatScalar = value.Left.BasicValueType.IsFloat() && !leftType.StartsWith("vec") && !rightType.StartsWith("vec");
            if (isFloatScalar && NaNSafeCompare(value, $"{left}", $"{right}", op) is string compare)
            {
                AppendLine($"{target} = {compare};");
            }
            else
            {
                // For unsigned integer comparisons (`uint <= uintConst` etc.),
                // GLSL ES 3.0's signed-int operators produce the wrong result —
                // values with the high bit set compare as negative. Cast to
                // uint so the comparison uses unsigned semantics.
                //
                // ILGPU's IR represents both signed and unsigned ints as
                // BasicValueType.Int32 with a `IsUnsignedOrUnordered` flag on
                // the CompareValue node. The GLSL TypeGenerator maps
                // BasicValueType.Int32 → "int" by default; without this fix,
                // `state.Rng <= 0x800000u` evaluated as signed and Tuvok's
                // libopus Normalize loop ran indefinitely on WebGL until the
                // safety cap fired (rng=0x80000000 signed = -2147483648 < 0x800000).
                bool isIntegerType = (leftType == "int" || leftType == "uint")
                    && (rightType == "int" || rightType == "uint");
                if (value.IsUnsignedOrUnordered && isIntegerType
                    && value.Kind != CompareKind.Equal && value.Kind != CompareKind.NotEqual)
                {
                    AppendLine($"{target} = uint({left}) {op} uint({right});");
                }
                else
                {
                    AppendLine($"{target} = {left} {op} {right};");
                }
            }
        }

        // Sign-extend the low 16/8 bits of a 32-bit GLSL int WITHOUT shifting a bit into the sign
        // position. The obvious `(x << 16) >> 16` is UNDEFINED BEHAVIOR in GLSL ES 3.0 when bit 15
        // is set: `0x8000 << 16 == 0x80000000` overflows a signed int, and ANGLE/drivers may return
        // 0 instead of the expected value (this is why `(short)0x8000 >> 15` returned 0x1 on WebGL).
        // The `(v ^ signbit) - signbit` idiom is fully defined: mask to width, flip the sign bit,
        // subtract it back. e.g. 0x8000 -> (0 - 0x8000) = 0xFFFF8000; 0x7FFF -> (0xFFFF - 0x8000) = 0x7FFF.
        /// <summary>Returns a GLSL expression sign-extending the low 16 bits of the int <paramref name="expr"/>.</summary>
        /// <param name="expr">A GLSL int expression.</param>
        /// <returns>The sign-extended expression.</returns>
        protected static string SignExtend16(string expr) =>
            $"(((({expr}) & 0xFFFF) ^ 0x8000) - 0x8000)";
        /// <summary>Returns a GLSL expression sign-extending the low 8 bits of the int <paramref name="expr"/>.</summary>
        /// <param name="expr">A GLSL int expression.</param>
        /// <returns>The sign-extended expression.</returns>
        protected static string SignExtend8(string expr) =>
            $"(((({expr}) & 0xFF) ^ 0x80) - 0x80)";

        /// <summary>Emits a type conversion using <see cref="BuildConvertExpression"/>.</summary>
        /// <param name="value">The IR value.</param>
        /// <summary>
        /// <paramref name="x"/> with its bits ORed with a zero the shader compiler cannot prove (gl_VertexID &gt;&gt; 31: a vertex id is
        /// never negative), so the compiler can make no assumption about the value.
        /// </summary>
        /// <remarks>
        /// ⚠️ ANGLE's D3D compile of a value built in a loop nest from loop indices plus a buffer load treated it as a whole number:
        /// floor(x) and float(int(x)) both came back as x (SpawnDev.ILGPU.ML DeformConv on WebGL, 2026-11-08: the bilinear +1 corners
        /// got no weight; DeformConv_Bisect_V1Decomposed_MatchesCpu). The same GLSL outside a loop was right.
        /// </remarks>
        protected static string OpaqueFloat(string x) => $"uintBitsToFloat(floatBitsToUint({x}) | uint(gl_VertexID >> 31))";

        public virtual void GenerateCode(ConvertValue value)
        {
            var target = Load(value);
            var source = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {BuildConvertExpression(value, source)};");
        }

        /// <summary>
        /// The expression for a Math/XMath call on EMULATED f64 operands (vec2 Dekker / vec4 Ozaki is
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
                    _ when name.Contains("Sign") => $"(f64_lt({a[0]}, f64_from_f32(0.0)) ? -1 : (f64_gt({a[0]}, f64_from_f32(0.0)) ? 1 : 0))",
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
        /// Registered Math intrinsic handlers emit the GLSL built-in, which on an emulated-f64
        /// vec2/vec4 runs per component. Emits the exact form instead and returns true, or returns
        /// false for a non-emulated call.
        /// </summary>
        private static bool TryEmitEmulatedF64Intrinsic(WebGLBackend backend, GLSLCodeGenerator cg, Value value, string name)
        {
            if (value is not MethodCall mc || !backend.EnableF64Emulation || mc.Count == 0
                || mc[0].Resolve().BasicValueType != BasicValueType.Float64)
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
        /// Math.CopySign for a scalar float: |x| carrying the SIGN BIT of y (a `y &lt; 0.0` test
        /// misses -0.0).
        /// </summary>
        protected static string CopySignExpression(string x, string y) =>
            $"(((floatBitsToUint({y}) >> 31u) != 0u) ? -abs({x}) : abs({x}))";

        /// <summary>
        /// The GLSL expression for a <see cref="ConvertValue"/> - shared by kernel bodies and
        /// [NoInlining] helper functions so a conversion means the same thing in both. (Helpers
        /// used to emit a plain constructor cast, so `(ulong)someUint` in a helper became
        /// `uvec2(x)`, which REPLICATES the scalar into both words: the high word held x instead
        /// of 0 - exact only for 0.)
        /// </summary>
        protected string BuildConvertExpression(ConvertValue value, Variable source)
        {
            // A Half is held in a float (no native f16 on WebGL), so a conversion INTO Half must round to fp16 itself:
            // it was the plain float conversion, and float -> Half -> float returned the input (8,711 of 8,716 values;
            // SpawnDev.ILGPU.ML's exact fp16 hi + lo split, Tuvok 2026-11-14). _f32_to_f16 is IEEE round to nearest even.
            // bf16 / FP8 / FP4 (also held in a float) had the same identity conversion (Tuvok, 2026-11-14).
            // An (emulated) double is demoted with round-to-odd, so the rounding to the narrow type is the only one, as
            // from a double on the host (through f64_to_f32 a double just above a midpoint of the type rounded twice).
            string core = value.Value.BasicValueType == BasicValueType.Float64
                && value.BasicValueType is BasicValueType.Float16 or BasicValueType.BFloat16 or BasicValueType.Float8E4M3
                    or BasicValueType.Float8E5M2 or BasicValueType.Float4E2M1
                ? $"f64_to_f32_rto({source})"
                : BuildConvertExpressionCore(value, source);
            if (value.Value.BasicValueType != value.BasicValueType)
            {
                switch (value.BasicValueType)
                {
                    case BasicValueType.Float16: return $"_f16_to_f32(_f32_to_f16(float({core})))";
                    case BasicValueType.BFloat16: return $"_bf16_to_f32(_f32_to_bf16(float({core})))";
                    case BasicValueType.Float8E4M3: return $"_e4m3_to_f32(_f32_to_e4m3(float({core})))";
                    case BasicValueType.Float8E5M2: return $"_e5m2_to_f32(_f32_to_e5m2(float({core})))";
                    case BasicValueType.Float4E2M1: return $"_e2m1_to_f32(_f32_to_e2m1(float({core})))";
                }
            }
            return core;
        }

        private string BuildConvertExpressionCore(ConvertValue value, Variable sourceVariable)
        {
            var targetType = TypeGenerator[value.Type];
            var sourceType = TypeGenerator[value.Value.Type];

            // A SUB-WORD source (Int8 / Int16, held in an int) is re-extended by THIS convert's sign before any
            // widening, to every target (int, float, emulated i64 / f64), as the Wasm backend does: the IR's integer
            // types carry no sign, so the int may hold the value extended either way, and the convert's SourceUnsigned
            // is the one authoritative sign. The case that broke: a sign reinterpret the IR elides (byte and sbyte are
            // both Int8): PrecisionConvert.ConvertToSingle((sbyte)byteView[i]) was float() of the zero-extended byte
            // (255, not -1), (long)(sbyte)b likewise (through 5.4.61); `(short)Interop.FloatAsInt(half) >> 15`
            // (AscendingHalf's ones-complement mask) needs the sign-extended int. Idempotent.
            string source = sourceVariable.ToString();
            var subWordSource = value.Value.BasicValueType;
            if ((subWordSource == BasicValueType.Int8 || subWordSource == BasicValueType.Int16)
                && sourceType == "int" && value.BasicValueType != subWordSource)
            {
                bool unsignedSubWord = (value.Flags & ConvertFlags.SourceUnsigned) == ConvertFlags.SourceUnsigned;
                source = subWordSource == BasicValueType.Int8
                    ? (unsignedSubWord ? $"({source} & 0xFF)" : SignExtend8(source))
                    : (unsignedSubWord ? $"({source} & 0xFFFF)" : SignExtend16(source));
            }

            bool isEmulatedF64Target = Backend.IsF64Type(targetType);
            bool isEmulatedI64Target = Backend.EnableI64Emulation && targetType == "uvec2";
            bool isEmulatedF64Source = Backend.IsF64Type(sourceType);
            bool isEmulatedI64Source = Backend.EnableI64Emulation && sourceType == "uvec2";

            // Detect unsigned source conversion (e.g. uint → float). Unsigned 32-bit values are
            // typed "int" (IR Int32 carries no signedness; the convert's flag does).
            bool isSourceUnsigned = (value.Flags & ConvertFlags.SourceUnsigned) == ConvertFlags.SourceUnsigned;
            bool isUnsigned32Source = sourceType == "uint" || (isSourceUnsigned && sourceType == "int");
            bool isTargetUnsigned = (value.Flags & ConvertFlags.TargetUnsigned) == ConvertFlags.TargetUnsigned;

            // Every integer <-> emulated-f64 and 64-bit-integer <-> float conversion below runs in the
            // integer domain (GLSLEmulationLibrary's exact conversion functions): the old versions
            // went through float or a 32-bit int, so (double)int.MaxValue came out 2147483648,
            // (int)12345678.75 came out 12345679 and (float)(2^40 + 1) came out 1. Float -> integer
            // truncates and SATURATES like .NET 9+ (NaN -> 0).
            if (isEmulatedF64Target)
            {
                if (isEmulatedF64Source) return source.ToString();
                if (isEmulatedI64Source) return isSourceUnsigned ? $"f64_from_u64({source})" : $"f64_from_i64({source})";
                if (sourceType == "float") return $"f64_from_f32({source})";
                if (isUnsigned32Source) return $"f64_from_u32(uint({source}))";
                if (sourceType == "int") return $"f64_from_i32({source})";
                return $"f64_from_f32(float({source}))";
            }
            if (isEmulatedI64Target)
            {
                if (isEmulatedI64Source) return source.ToString();
                if (isEmulatedF64Source) return isTargetUnsigned ? $"f64_to_u64({source})" : $"f64_to_i64({source})";
                if (sourceType == "float") return isTargetUnsigned ? $"f32_to_u64({source})" : $"f32_to_i64({source})";
                // Zero-extend an unsigned 32-bit source (C# uint -> ulong/long); only a signed
                // source sign-extends. i64_from_i32 on a uint >= 2^31 set the high word to all ones.
                if (isUnsigned32Source) return $"u64_from_u32(uint({source}))";
                if (sourceType == "int") return $"i64_from_i32({source})";
                return $"i64_from_i32(int({source}))";
            }
            if (isEmulatedF64Source)
            {
                if (targetType == "float") return $"f64_to_f32({source})";
                if (targetType == "int")
                {
                    string r = isTargetUnsigned ? $"int(f64_to_u32({source}))" : $"f64_to_i32({source})";
                    var dst = value.Type.BasicValueType;
                    if (dst == BasicValueType.Int16) return isTargetUnsigned ? $"({r} & 0xFFFF)" : SignExtend16(r);
                    if (dst == BasicValueType.Int8) return isTargetUnsigned ? $"({r} & 0xFF)" : SignExtend8(r);
                    return r;
                }
                if (targetType == "uint") return $"f64_to_u32({source})";
                return $"{targetType}(f64_to_f32({source}))";
            }
            if (isEmulatedI64Source)
            {
                if (targetType == "int")
                {
                    // An Int8 / Int16 target narrows further: an 8/16-bit value lives in an int extended by its
                    // sign, and a later convert of it reads that int (u8 -> float is float(uint(x))).
                    // (byte)longValue kept the whole low word: a long 0x5A5A3CC8 became 1.5e9 instead of 200
                    // through PrecisionConvert (5.4.60).
                    string r = $"i64_to_i32({source})";
                    var dst = value.Type.BasicValueType;
                    if (dst == BasicValueType.Int16) return isTargetUnsigned ? $"({r} & 0xFFFF)" : SignExtend16(r);
                    if (dst == BasicValueType.Int8) return isTargetUnsigned ? $"({r} & 0xFF)" : SignExtend8(r);
                    return r;
                }
                if (targetType == "uint") return $"u64_to_u32({source})";
                if (targetType == "float") return isSourceUnsigned ? $"u64_to_f32({source})" : $"i64_to_f32({source})";
                return $"{targetType}(i64_to_i32({source}))";
            }

            // Unsigned int → float: must cast through uint to preserve unsigned value
            if (isSourceUnsigned && sourceType == "int" && targetType == "float")
                return $"float(uint({source}))";

            // Build the cast expression. Skip redundant cast when types match.
            // float -> int / uint through OpaqueFloat: in a loop nest ANGLE's D3D compile dropped the conversion and kept the
            // fraction (float(int(-0.5)) came back -0.5) - see OpaqueFloat.
            string castExpr = (targetType == sourceType)
                ? source.ToString()
                : sourceType == "float" && (targetType == "int" || targetType == "uint")
                    ? $"{targetType}({OpaqueFloat(source.ToString())})"
                    : $"{targetType}({source})";
            // Float -> uint: a uint lives in an int, and int(f) of a float >= 2^31 is out of int's range, so
            // (uint)3e9f and PrecisionConvert.ConvertFromSingle<uint>(3e9f) came out 2147483520 (5.4.60).
            // Truncate to uint and keep the bits.
            if (targetType == "int" && sourceType == "float" && isTargetUnsigned
                && value.Type.BasicValueType == BasicValueType.Int32)
                return $"int(uint({OpaqueFloat(source.ToString())}))";

            // Sub-word narrowing for Int16 / Int8 targets - same pattern as
            // WGSL + Wasm fixes. GLSL has no native int16/int8 so `int(int_val)`
            // is identity. `(short)((x + (1 << 13)) >> 14)` in butterfly
            // arithmetic needs explicit narrowing or high bits leak into
            // downstream stages (Tuvok's Vp9Idct16x16Kernel residual).
            if (targetType == "int")
            {
                var dstBasicType = value.Type.BasicValueType;
                if (dstBasicType == BasicValueType.Int16)
                    castExpr = isTargetUnsigned ? $"({castExpr} & 0xFFFF)" : SignExtend16(castExpr);
                else if (dstBasicType == BasicValueType.Int8)
                    castExpr = isTargetUnsigned ? $"({castExpr} & 0xFF)" : SignExtend8(castExpr);
                // A widening from a sub-word source was re-extended at the top (source).
            }
            return castExpr;
        }

        // Memory Operations — GLSL has no pointers; arrays accessed directly
        /// <summary>
        /// Emits a load: from the recorded <c>array[index]</c> expression for a local array element, otherwise a
        /// copy of the source variable.
        /// </summary>
        /// <param name="loadVal">The IR load.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.Load loadVal)
        {
            if (TryLoadLocalFieldSpan(loadVal)) return;
            var target = Load(loadVal);
            var source = Load(loadVal.Source);
            Declare(target);
            // If the source is a LAEA pointer, use the array[index] expression
            if (_leaArrayExprs.TryGetValue(source.Name, out var arrayExpr))
                AppendLine($"{target} = {arrayExpr};");
            else
                AppendLine($"{target} = {source};");
        }

        /// <summary>
        /// Emits a store: to the recorded <c>array[index]</c> expression for a local array element, otherwise an
        /// assignment to the address variable (cast to its type if needed).
        /// </summary>
        /// <param name="storeVal">The IR store.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.Store storeVal)
        {
            if (TryStoreLocalFieldSpan(storeVal)) return;
            var address = Load(storeVal.Target);
            var val = Load(storeVal.Value);
            // If the address is a LAEA pointer, use the array[index] expression
            if (_leaArrayExprs.TryGetValue(address.Name, out var arrayExpr))
            {
                AppendLine($"{arrayExpr} = {val};");
            }
            else
            {
                // GLSL ES 3.0: cast value to match address type if needed
                string valExpr = CastIfNeeded(val, address.Type);
                AppendLine($"{address} = {valExpr};");
            }
        }

        /// <summary>Whether <paramref name="ptr"/> addresses atomic storage. Always false on WebGL (no atomics).</summary>
        /// <param name="ptr">The pointer value.</param>
        /// <returns>False in the base implementation.</returns>
        protected virtual bool IsAtomicPointer(Value ptr) => false;

        /// <summary>Base implementation declares the target and emits only a comment.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LoadElementAddress value)
        {
            SpawnDev.ILGPU.UnsupportedKernelFeatureException.ThrowIfMovedPointer(global::ILGPU.Runtime.AcceleratorType.WebGL, value);
            var target = Load(value);
            var source = Load(value.Source);
            var offset = Load(value.Offset);
            // In GLSL, array element access is source[offset]
            // We store the expression as a reference for later Load/Store
            Declare(target);
            AppendLine($"// LEA: {target} = {source}[{offset}]");
        }

        /// <summary>Base implementation copies the view's pointer value.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.NewView value)
        {
            var target = Load(value);
            var source = Load(value.Pointer);
            Declare(target);
            AppendLine($"{target} = {source}; // newView");
        }

        /// <summary>
        /// Default GetViewLength handler: throws (the length of a view is known only where the view resolves to a
        /// kernel parameter or a local array). Overridden in GLSLKernelFunctionGenerator to emit the u_param{N}_length
        /// uniform that was set at dispatch time. It used to emit 0: a loop to view.Length ran zero times.
        /// </summary>
        /// <exception cref="NotSupportedException">Always.</exception>
        public virtual void GenerateCode(global::ILGPU.IR.Values.GetViewLength value) =>
            throw new NotSupportedException(
                $"WebGL backend: the length of view '{value.View}' cannot be resolved in method '{Method?.Name ?? "unknown"}' " +
                "(it does not trace to a kernel parameter or a local array).");

        /// <summary>Base implementation declares the target and emits only a comment.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LoadFieldAddress value)
        {
            var target = Load(value);
            var source = Load(value.Source);
            Declare(target);
            string fieldName = $"field_{value.FieldSpan.Index}";
            if (IsIndexType(value.Source.Type))
            {
                fieldName = value.FieldSpan.Index switch
                {
                    0 => "x",  1 => "y",  2 => "z",  _ => fieldName
                };
            }
            AppendLine($"// LFA: {target} = {source}.{fieldName}");
            // A field of a LOCAL struct variable (a scalar struct alloca: a struct passed `ref` into an inlined helper):
            // loads and stores through this address are that field. Before, they read and wrote the int-typed address
            // variable itself - SpawnDev.Codecs' FLAC bit writer (int, int, long state) failed GLSL compilation with
            // "cannot convert from 'highp 2-component vector of uint' to 'highp int'" at every field access
            // (FlacFrameHeaderKernel: 498 of them, 2026-10-26).
            // The source is the struct alloca itself, or a value the generator gave the alloca's variable (170 of the
            // 411 field addresses of the FLAC-shaped test kernel): decided by the GLSL variable as well.
            string? local = null;
            int first = value.FieldSpan.Index;
            if (IsLocalStructAlloca(value.Source.Resolve()) || _localStructVariables.Contains(source.Name))
                local = source.ToString();
            // An element of a local array (t[i].B = 7), and a struct inside a local struct or element (t[i].Inner): until
            // 2026-12-22 such stores were lost and the loads read 0.
            else if (_leaArrayExprs.TryGetValue(source.Name, out var element))
                local = element;
            else if (_localFieldSpans.TryGetValue(source.Name, out var outer))
            {
                local = outer.Struct;
                first += outer.First;
                fieldName = $"field_{first}";
            }
            if (local is null) return;
            if (value.FieldSpan.Span == 1)
                _leaArrayExprs[target.Name] = $"{local}.{fieldName}";
            else
                _localFieldSpans[target.Name] = (local, first, value.FieldSpan.Span);
        }

        /// <summary>
        /// Addresses of a struct INSIDE a local struct or inside an element of a local array. GLSL structs are flat (every leaf
        /// is a field_N), so the inner struct is not one lvalue but <c>Count</c> fields of the outer one, starting at <c>First</c>.
        /// </summary>
        protected readonly Dictionary<string, (string Struct, int First, int Count)> _localFieldSpans = new();

        /// <summary>Emits the load of a struct inside a local struct field by field; false for any other address.</summary>
        protected bool TryLoadLocalFieldSpan(global::ILGPU.IR.Values.Load loadVal)
        {
            if (!_localFieldSpans.TryGetValue(Load(loadVal.Source).Name, out var span)) return false;
            var target = Load(loadVal);
            Declare(target);
            for (int i = 0; i < span.Count; i++)
                AppendLine($"{target}.field_{i} = {span.Struct}.field_{span.First + i};");
            return true;
        }

        /// <summary>Emits the store of a struct inside a local struct field by field; false for any other address.</summary>
        protected bool TryStoreLocalFieldSpan(global::ILGPU.IR.Values.Store storeVal)
        {
            if (!_localFieldSpans.TryGetValue(Load(storeVal.Target).Name, out var span)) return false;
            var source = Load(storeVal.Value);
            for (int i = 0; i < span.Count; i++)
                AppendLine($"{span.Struct}.field_{span.First + i} = {source}.field_{i};");
            return true;
        }

        /// <summary>Names of the GLSL variables that hold a local struct (a scalar struct alloca).</summary>
        protected readonly HashSet<string> _localStructVariables = new();

        /// <summary>
        /// True for a scalar (non-array) alloca of a struct type that is a GLSL struct variable: not a scalarized
        /// array (an alloca used by a NewView stays an int index).
        /// </summary>
        protected static bool IsLocalStructAlloca(Value value)
        {
            if (value is not Alloca alloca || alloca.IsArrayAllocation(out _)) return false;
            if (alloca.AllocaType is not global::ILGPU.IR.Types.StructureType) return false;
            foreach (var use in alloca.Uses)
            {
                if (use.Resolve() is global::ILGPU.IR.Values.NewView) return false;
            }
            return true;
        }

        /// <summary>
        /// For an array allocation, declares a GLSL local array plus an int pointer variable set to 0;
        /// scalar allocations emit nothing here.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(Alloca value)
        {
            NoteSharedAllocation(value);
            // Handle array allocations: declare GLSL local arrays
            if (value.IsArrayAllocation(out var lengthVal))
            {
                int arraySize = lengthVal.Int32Value;
                string elementType = TypeGenerator[value.AllocaType];
                string arrayName = $"local_arr_{_localArrayCounter++}";
                var target = Load(value);
                _allocaArrayNames[target.Name] = arrayName;
                bool firstPtrDecl = declaredVariables.Add(target.Name);
                AppendLine($"{elementType} {arrayName}[{arraySize}];");
                // Declare the alloca's pointer variable as an integer offset=0 so that
                // downstream "generic LEA" codegen emitting `v_target = v_alloca + offset`
                // compiles - the result is an absolute index into local_arr_N. Without
                // this, WebGL shader compile fails with "undeclared identifier" on
                // v_alloca whenever loop-unrolled LEAs survive SSAStructureConstruction
                // (Tuvok 2026-04-24 VP9 iDCT 8x8 path, LocalMemory<int>(64)).
                if (firstPtrDecl)
                    AppendLine($"int {target.Name} = 0;");
            }
        }

        /// <summary>
        /// Declares a GLSL local array sized by the product of the constant dimensions (at function scope while
        /// <see cref="HoistDeclarations"/> is set) and an int variable that stands for its address.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.NewArray value)
        {
            string elementType = TypeGenerator[value.Type.ElementType];
            int arraySize = SpawnDev.ILGPU.CodeGen.LocalArrays.DeclaredLength(value);
            string arrayName = $"local_arr_{_localArrayCounter++}";
            var target = Load(value);
            _allocaArrayNames[target.Name] = arrayName;
            bool firstPtrDecl = declaredVariables.Add(target.Name);
            if (HoistDeclarations)
            {
                VariableBuilder.AppendLine($"    {elementType} {arrayName}[{arraySize}];");
                if (firstPtrDecl)
                    VariableBuilder.AppendLine($"    int {target.Name} = 0;");
                // declared once for the whole function: a new array in every pass of a loop starts at zero
                if (_localArrays.IsCreatedInLoop(value))
                {
                    string zero = value.Type.ElementType is StructureType structType
                        ? GetStructDefaultInitializer(structType) : GetDefaultValue(elementType);
                    AppendLine($"for (int _z = 0; _z < {arraySize}; _z++) {arrayName}[_z] = {zero};");
                }
            }
            else
            {
                AppendLine($"{elementType} {arrayName}[{arraySize}];");
                if (firstPtrDecl)
                    AppendLine($"int {target.Name} = 0;");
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
        /// Records the <c>array[index]</c> expression for a local array element so later loads and stores
        /// use it directly; emits only a comment.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.LoadArrayElementAddress value)
        {
            var target = Load(value);
            var arraySource = Load(value.ArrayValue);
            string indexVar = SpawnDev.ILGPU.CodeGen.LocalArrays.Index(value, index => Load(index).ToString());
            // Map from the Alloca variable to the actual array name
            string arrayName = _allocaArrayNames.TryGetValue(arraySource.Name, out var name)
                ? name : arraySource.Name;
            _leaArrayExprs[target.Name] = $"{arrayName}[{indexVar}]";
            AppendLine($"// LAEA: {target} -> {arrayName}[{indexVar}]");
        }

        /// <summary>
        /// The emulated-f64 components of the constant <paramref name="d"/>, computed on the host EXACTLY as the shader's
        /// f64_from_ieee754_bits computes them for a loaded value (the same single-precision operations, which C# performs in
        /// IEEE single like the GPU): the (hi, lo) Dekker pair, or the four renormalised Ozaki components.
        /// </summary>
        internal static float[] F64ConstantComponents(double d, bool ozaki)
        {
            ulong bits = BitConverter.DoubleToUInt64Bits(d);
            uint lo = (uint)bits, hi = (uint)(bits >> 32);
            uint sign = hi & 0x80000000u;
            uint exponent = (hi >> 20) & 0x7FFu;
            uint mHi20 = hi & 0xFFFFFu;
            int e = (int)exponent - 1023, f32Exp = e + 127;
            uint fe = (uint)Math.Clamp(f32Exp, 1, 254);
            float Single(float x) => x;
            float[] One(uint b) => ozaki ? new[] { BitConverter.UInt32BitsToSingle(b), 0f, 0f, 0f } : new[] { BitConverter.UInt32BitsToSingle(b), 0f };
            // _f64_bits_to_components' special cases, in its order of precedence.
            if (exponent == 0u && mHi20 == 0u && lo == 0u) return One(sign);
            if (exponent == 0x7FFu) return One(sign | (((mHi20 | lo) != 0u) ? 0x7FC00000u : 0x7F800000u));
            // Below the f32 exponent range: the nearest f32 (a subnormal or zero), _f64_bits_to_f32_rn. Above it: (FLT_MAX,
            // 2^103) unrenormalised, the smallest double that rounds to f32 infinity (finite; (float) gives infinity).
            if (f32Exp <= 0) return One(BitConverter.SingleToUInt32Bits((float)d));
            if (f32Exp >= 255)
            {
                float sgn = sign != 0u ? -1f : 1f, max = sgn * float.MaxValue, half = sgn * MathF.ScaleB(1f, 103);
                return ozaki ? new[] { max, half, 0f, 0f } : new[] { max, half };
            }
            uint c0 = 0x800000u | (mHi20 << 3) | (lo >> 29), c1 = (lo >> 5) & 0xFFFFFFu, c2 = lo & 0x1Fu;
            float sg = sign != 0u ? -1f : 1f;
            float f0 = BitConverter.UInt32BitsToSingle(sign | (fe << 23) | (c0 & 0x7FFFFFu));
            float f1 = sg * MathF.ScaleB(c1, e - 47);
            float f2 = sg * MathF.ScaleB(c2, e - 52);
            if (f1 == 0f && f2 == 0f) return ozaki ? new[] { f0, 0f, 0f, 0f } : new[] { f0, 0f };
            if (!ozaki)
            {
                float l = Single(f1 + f2), sum = Single(f0 + l);
                // unrenormalised at the overflow edge, as the shader
                return float.IsFinite(sum) ? new[] { sum, Single(l - Single(sum - f0)) } : new[] { f0, l };
            }
            // f32_quick_renorm(vec4(f0, f1, f2, 0), 0)
            static (float S, float E) Qts(float a, float b) { float s = a + b; return (s, b - (s - a)); }
            float r0 = f0, r1 = f1, r2 = f2, r3 = 0f, r4 = 0f;
            var (s1, t3) = Qts(r3, r4);
            var (s2, t2) = Qts(r2, s1);
            var (s3, t1) = Qts(r1, s2);
            var (o0, t0) = Qts(r0, s3);
            (float s5, t2) = Qts(t2, t3);
            (float s6, t1) = Qts(t1, s5);
            (float o1, t0) = Qts(t0, s6);
            (float s8, t1) = Qts(t1, t2);
            (float o2, t0) = Qts(t0, s8);
            // the components themselves when the renormalisation overflows, as the shader
            return float.IsFinite(o0) ? new[] { o0, o1, o2, Single(t0 + t1) } : new[] { f0, f1, f2, 0f };
        }

        // Constants
        /// <summary>
        /// Emits a constant. Emulated f64 constants are decoded on the host into their vec2/vec4 components
        /// (as raw float bits), emulated i64 constants become <c>uvec2(lo, hi)</c>, and Inf/NaN use
        /// <c>uintBitsToFloat</c> since GLSL ES 3.0 has no literal for them.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(PrimitiveValue value)
        {
            var target = Load(value);
            var type = TypeGenerator[value.Type];
            Declare(target);

            bool isEmulatedF64 = Backend.EnableF64Emulation && value.BasicValueType == BasicValueType.Float64;
            bool isEmulatedI64 = Backend.EnableI64Emulation && value.BasicValueType == BasicValueType.Int64;

            if (isEmulatedF64)
            {
                // Decode on the HOST (exactly as the shader would) and emit raw bits. Do NOT emit
                // f64_from_ieee754_bits(<const>u, <const>u): with constant arguments ANGLE/FXC folds the decode and
                // reassociates its error term `l - (s * u_one - c.x)` into `(l + c.x) - s * u_one`, which rounds the
                // low half to exactly 0 - a branch-assigned 1e-14 became float(1e-14), so 1.0 / x = 100000001754833
                // (WebGL only; test BackendTestBase.F64_BranchAssignedConstant_KeepsLowHalf).
                if (Backend.UseIeeeF64Emulation)
                {
                    // Ieee: the bit pattern itself (integers: nothing for a compiler to fold or reassociate)
                    ulong cbits = BitConverter.DoubleToUInt64Bits(value.Float64Value);
                    AppendLine($"{target} = emu_f64i({(uint)cbits}u, {(uint)(cbits >> 32)}u);");
                    return;
                }
                var parts = F64ConstantComponents(value.Float64Value, Backend.UseOzakiF64Emulation);
                // a -0 component (the hi part of -0.0) as a value ANGLE cannot fold: uintBitsToFloat(0x80000000u) came out +0
                AppendLine($"{target} = vec{parts.Length}({string.Join(", ", parts.Select(f => BitConverter.SingleToUInt32Bits(f) == 0x80000000u ? "uintBitsToFloat(2147483648u | uint(gl_VertexID >> 31))" : $"uintBitsToFloat({BitConverter.SingleToUInt32Bits(f)}u)"))});");
                return;
            }

            if (isEmulatedI64)
            {
                long longVal = value.Int64Value;
                uint lo = (uint)(longVal & 0xFFFFFFFF);
                uint hi = (uint)((ulong)longVal >> 32);
                AppendLine($"{target} = uvec2({lo}u, {hi}u);");
                return;
            }

            string valStr = value.BasicValueType switch
            {
                BasicValueType.Int1 => value.Int1Value ? "true" : "false",
                BasicValueType.Int8 => value.Int8Value.ToString(),
                BasicValueType.Int16 => value.Int16Value.ToString(),
                BasicValueType.Int32 => value.Int32Value == int.MinValue
                    // ANGLE/ESSL3 reject the literal `-2147483648` ("integer overflow"
                    // because it parses as `-(2147483648)` and 2147483648 is not a
                    // valid signed-int literal). The previous workaround substituted
                    // `-2147483647` (bit pattern 0x80000001), which silently corrupted
                    // every constant that needed the exact bit pattern 0x80000000 —
                    // libopus Normalize loops, range-coder constants, IEEE -0.0
                    // bitcasts, etc. (Surfaced 2026-05-04 by Tests23_BareUintShift.)
                    // Real fix: emit as uint→int bitcast which produces the exact
                    // bit pattern with no parser issue and no UB.
                    ? "int(2147483648u)"
                    : value.Int32Value.ToString(),
                BasicValueType.Int64 => value.Int64Value.ToString(),
                BasicValueType.Float16 => FormatFloat((float)value.Float16Value),
                BasicValueType.BFloat16 => FormatFloat((float)value.BFloat16Value),
                BasicValueType.Float8E4M3 => FormatFloat((float)value.Float8E4M3Value),
                BasicValueType.Float8E5M2 => FormatFloat((float)value.Float8E5M2Value),
                BasicValueType.Float4E2M1 => FormatFloat((float)value.Float4E2M1Value),
                BasicValueType.QInt4 => ((int)value.QInt4Value).ToString(), // packed 4-bit -> sign-extended int
                BasicValueType.Float32 => FormatFloat(value.Float32Value),
                BasicValueType.Float64 => FormatFloat((float)value.Float64Value),
                _ => "0"
            };

            if (value.BasicValueType != BasicValueType.Int1)
                AppendLine($"{target} = {type}({valStr});");
            else
                AppendLine($"{target} = {valStr};");
        }

        private string FormatFloat(float value)
        {
            // Inf / NaN have no GLSL ES 3.0 literal form; emit via
            // uintBitsToFloat(u32) of the IEEE 754 bit pattern. Pre-fix this
            // branch substituted +Inf with 3.402823e+38 (= float.MaxValue),
            // which silently broke any kernel that compared against +Inf -
            // notably IsInf, where (x == +Inf || x == -Inf) became
            // (x == MaxValue || x == -MaxValue), returning 0 for actually-
            // infinite x. See _DevComms/SpawnDev.ILGPU/data-to-geordi-isinf-
            // wgsl-glsl-codegen-bug-2026-04-28.md.
            if (float.IsPositiveInfinity(value)) return "uintBitsToFloat(0x7F800000u)";
            if (float.IsNegativeInfinity(value)) return "uintBitsToFloat(0xFF800000u)";
            if (float.IsNaN(value)) return "uintBitsToFloat(0x7FC00000u)";
            // -0: "-0.0" (the negation of 0.0) and even uintBitsToFloat(0x80000000u) came out +0 (folded by ANGLE / D3D;
            // Tuvok 2026-11-09) - OR in a value the compiler cannot prove zero, as OpaqueFloat does
            if (value == 0f && float.IsNegative(value)) return "uintBitsToFloat(0x80000000u | uint(gl_VertexID >> 31))";
            // Nine digits of the largest float are more than it (3.40282347E+38), and ANGLE makes infinity of a literal above it
            if (value is float.MaxValue or float.MinValue) return $"uintBitsToFloat(0x{BitConverter.SingleToUInt32Bits(value):X8}u)";
            var str = value.ToString("G9", System.Globalization.CultureInfo.InvariantCulture);
            if (!str.Contains('.') && !str.Contains('e') && !str.Contains('E'))
                str += ".0";
            return str;
        }

        /// <summary>Emits the zero/default value of the type (a full per-field constructor for structs).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(NullValue value)
        {
            var target = Load(value);
            Declare(target);
            // GLSL struct constructors require all fields — cannot use structType(0)
            if (value.Type is StructureType structType)
            {
                AppendLine($"{target} = {GetStructDefaultInitializer(structType)}; // null");
            }
            else
            {
                AppendLine($"{target} = {GetDefaultValue(target.Type)}; // null");
            }
        }

        /// <summary>
        /// A barrier needs no code: a warp is one thread, and a group barrier waits for nobody in the one-thread group
        /// the kernel is allowed to run in. <c>Group.Barrier</c> is recorded as a group feature (<see cref="NoteGroupFeature"/>):
        /// a launch with more than one thread per group refuses the kernel (no thread of a WebGL dispatch can wait for
        /// another, or see its writes). Until 2026-12-01 a larger group ran as if the barrier were not there.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(global::ILGPU.IR.Values.Barrier value)
        {
            if (value.Kind == BarrierKind.GroupLevel)
                NoteGroupFeature("Group.Barrier");
            // WebGL2 vertex shaders do not support barriers
            AppendLine("// barrier not supported in WebGL2 vertex shaders");
        }

        private readonly List<string> _groupFeatures;

        /// <summary>
        /// Records a group-communication feature the kernel uses (<see cref="GeneratorArgs.GroupFeatures"/>): exact in a
        /// one-thread group, refused by a launch with a larger one.
        /// </summary>
        /// <param name="feature">The feature, as the user wrote it.</param>
        protected void NoteGroupFeature(string feature)
        {
            lock (_groupFeatures)
            {
                if (!_groupFeatures.Contains(feature))
                    _groupFeatures.Add(feature);
            }
        }

        /// <summary>
        /// A shared-memory allocation. <c>SharedMemory.Allocate</c> becomes a private array per thread, which IS the
        /// group's memory in a one-thread group, and is recorded as a group feature (a launch with a larger group refuses
        /// the kernel: until 2026-12-01 it ran, and no thread saw what another wrote). Dynamic shared memory
        /// (<c>SharedMemory.GetDynamic</c>) throws at load: its length is set per launch, and a GLSL array needs a
        /// constant length.
        /// </summary>
        /// <param name="value">The allocation.</param>
        /// <exception cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException">Dynamic shared memory.</exception>
        protected void NoteSharedAllocation(Alloca value)
        {
            if (value.AddressSpace != MemoryAddressSpace.Shared)
                return;
            if (value.IsDynamicAllocation)
                throw SharedMemoryUnsupported("SharedMemory.GetDynamic (dynamic shared memory)");
            NoteGroupFeature("SharedMemory.Allocate");
        }

        /// <summary>The refusal of a shared-memory feature on WebGL.</summary>
        /// <param name="feature">The feature, as the user wrote it.</param>
        /// <returns>The exception to throw.</returns>
        protected static SpawnDev.ILGPU.UnsupportedKernelFeatureException SharedMemoryUnsupported(string feature) =>
            new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                feature: feature,
                backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                remediation: "WebGL2 Transform-Feedback vertex shaders have no shared (group) memory: each thread " +
                    "would get its own copy, and no thread would see what another wrote. Use WebGPU, Wasm, or a desktop " +
                    "backend. Consumers can declare RequiresSharedMemory = true on AcceleratorRequirements to filter " +
                    "WebGL at selection time.");

        /// <summary>GLSL has no strings; emits the string as a comment.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(StringValue value)
        {
            AppendLine($"// String: {value.String}");
        }

        /// <summary>Declares the phi's variable; the structured walker emits the incoming assignments.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(PhiValue value)
        {
            var target = Load(value);
            Declare(target);
        }

        // Structures
        /// <summary>Emits a GLSL struct constructor with one argument per field.</summary>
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

        /// <summary>Reads one structure field (<c>field_N</c>, or x/y/z on index types).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GetField value)
        {
            var target = Load(value);
            var source = Load(value.ObjectValue);
            Declare(target);
            string fieldName = $"field_{value.FieldSpan.Index}";
            if (IsIndexType(value.ObjectValue.Type))
            {
                fieldName = value.FieldSpan.Index switch
                {
                    0 => "x",  1 => "y",  2 => "z",  _ => fieldName
                };
            }
            AppendLine($"{target} = {source}.{fieldName};");
        }

        /// <summary>Copies the source structure and assigns one field (<c>field_N</c>, or x/y/z on index types).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(SetField value)
        {
            var target = Load(value);
            var source = Load(value.ObjectValue);
            var fieldValue = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {source};");
            string fieldName = $"field_{value.FieldSpan.Index}";
            if (IsIndexType(value.ObjectValue.Type))
            {
                fieldName = value.FieldSpan.Index switch
                {
                    0 => "x",  1 => "y",  2 => "z",  _ => fieldName
                };
            }
            AppendLine($"{target}.{fieldName} = {fieldValue};");
        }

        /// <summary>
        /// True when <paramref name="type"/> looks like an ILGPU Index1D/2D/3D type (by type name), whose
        /// fields map to the GLSL swizzles x, y, z.
        /// </summary>
        /// <param name="type">The IR type.</param>
        /// <returns>True for an index type.</returns>
        protected bool IsIndexType(TypeNode type)
        {
            var typeName = type.ToString();
            return typeName.Contains("Index") &&
                   (typeName.Contains("1D") || typeName.Contains("2D") || typeName.Contains("3D"));
        }

        // Device constants. WebGL has no workgroups: one vertex is one thread, and the dispatch lays the vertices out
        // group by group, each group's threads X fastest (vertex = groupLinear * groupSize + localLinear). The grid
        // and group sizes are the u_gridDim{X,Y,Z} / u_groupDim{X,Y,Z} uniforms WebGLBackend declares at the top of
        // every shader (before the [NoInlining] helpers, which are generated by this class too) and glWorker.js sets
        // per dispatch (an Index1D/2D/3D launch is a grid of one-thread groups). Until 2026-12-01 Y and Z were 0 / 1
        // whatever the launch (a 2D or 3D group launch read wrong indices), Grid.Idx ignored the group's Y and Z
        // sizes, an implicitly grouped launch had a 1x1 grid (Grid.GlobalIndex was 0 in every thread), and a helper
        // emitted 0 for all of them.
        private const string GroupSizeExpr = "(u_groupDimX * u_groupDimY * u_groupDimZ)";

        /// <summary>Emits the thread's group index in the grid (Grid.IdxX/Y/Z) from gl_VertexID.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GridIndexValue value)
        {
            var target = Load(value);
            Declare(target);
            string linearGroup = $"(gl_VertexID / {GroupSizeExpr})";
            if (value.Dimension == DeviceConstantDimension3D.X)
                AppendLine($"{target} = {linearGroup} % u_gridDimX;");
            else if (value.Dimension == DeviceConstantDimension3D.Y)
                AppendLine($"{target} = ({linearGroup} / u_gridDimX) % u_gridDimY;");
            else
                AppendLine($"{target} = ({linearGroup} / u_gridDimX) / u_gridDimY;");
        }

        /// <summary>Emits the thread's index in its group (Group.IdxX/Y/Z) from gl_VertexID.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GroupIndexValue value)
        {
            var target = Load(value);
            Declare(target);
            if (value.Dimension == DeviceConstantDimension3D.X)
                AppendLine($"{target} = gl_VertexID % u_groupDimX;");
            else if (value.Dimension == DeviceConstantDimension3D.Y)
                AppendLine($"{target} = (gl_VertexID / u_groupDimX) % u_groupDimY;");
            else
                AppendLine($"{target} = (gl_VertexID % {GroupSizeExpr}) / (u_groupDimX * u_groupDimY);");
        }

        /// <summary>Emits the grid size in groups (Grid.DimX/Y/Z).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GridDimensionValue value)
        {
            var target = Load(value);
            Declare(target);
            AppendLine($"{target} = u_gridDim{value.Dimension};");
        }

        /// <summary>Emits the group size in threads (Group.DimX/Y/Z).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(GroupDimensionValue value)
        {
            var target = Load(value);
            Declare(target);
            AppendLine($"{target} = u_groupDim{value.Dimension};");
        }

        /// <summary>Base implementation emits 1 (WebGL has no warps).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(WarpSizeValue value)
        {
            var target = Load(value);
            Declare(target);
            AppendLine($"{target} = 1; // No warps in WebGL2");
        }

        /// <summary>Base implementation emits 0 (WebGL has no warp lanes).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LaneIdxValue value)
        {
            var target = Load(value);
            Declare(target);
            AppendLine($"{target} = 0; // No lanes in WebGL2");
        }

        // Control Flow
        /// <summary>Emits <c>return;</c> or <c>return value;</c>.</summary>
        /// <param name="value">The IR return terminator.</param>
        public virtual void GenerateCode(ReturnTerminator value)
        {
            // GLSL allows `return` anywhere, including inside the structured walker's loops.
            if (value.IsVoidReturn)
                AppendLine("return;");
            else
            {
                var retVal = Load(value.ReturnValue);
                AppendLine($"return {retVal};");
            }
        }

        // Branches are never emitted as values: the structured walker (StructuredFlowWriter)
        // turns every branch into if/else/for/break/continue and emits its phi copies itself.
        // Reaching one of these means a block was emitted outside the walker - fail loudly
        // rather than silently dropping control flow (which is how [NoInlining] helpers lost
        // every loop and branch before).
        /// <summary>Always throws; branches are emitted only by the structured walker.</summary>
        /// <param name="branch">The IR branch.</param>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public virtual void GenerateCode(UnconditionalBranch branch) =>
            throw new InvalidOperationException($"GLSL: branch {branch} reached value codegen outside the structured walker ({Method.Name}).");

        /// <summary>Always throws; branches are emitted only by the structured walker.</summary>
        /// <param name="branch">The IR branch.</param>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public virtual void GenerateCode(IfBranch branch) =>
            throw new InvalidOperationException($"GLSL: branch {branch} reached value codegen outside the structured walker ({Method.Name}).");

        /// <summary>Always throws; branches are emitted only by the structured walker.</summary>
        /// <param name="branch">The IR branch.</param>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public virtual void GenerateCode(SwitchBranch branch) =>
            throw new InvalidOperationException($"GLSL: branch {branch} reached value codegen outside the structured walker ({Method.Name}).");

        /// <summary>
        /// An emulated 64-bit shift (<paramref name="shiftFn"/> = i64_shl / u64_shr / i64_shr on a
        /// uvec2 (lo, hi)). When the shift amount is a compile-time constant - every 64-bit rotate
        /// (`(x &gt;&gt; n) | (x &lt;&lt; (64 - n))`) and most shifts in hashing/crypto code - the result is
        /// emitted as a branch-free expression with exactly the library function's result for that
        /// amount, instead of a call whose three runtime branches (== 0, >= 64, >= 32) the driver
        /// compiler must process at EVERY inlined call site. Blake2b.Compress (96 G mixes x 8 shifts)
        /// took ANGLE/FXC ~10 s per inlined copy with the calls. Otherwise returns the plain call.
        /// </summary>
        protected static string ConstantEmulatedShiftOrCall(string shiftFn, string a, Value amount, string amountExpr)
        {
            if (amount.Resolve() is not PrimitiveValue pv)
                return $"{shiftFn}({a}, uint({amountExpr}))";
            // Same value the library sees through uint(...): a negative constant is >= 64.
            ulong c = pv.BasicValueType == BasicValueType.Int64
                ? unchecked((ulong)pv.Int64Value)
                : unchecked((uint)pv.Int32Value);
            if (c == 0)
                return a;
            switch (shiftFn)
            {
                case "i64_shl":
                    if (c >= 64) return "uvec2(0u, 0u)";
                    if (c >= 32) return $"uvec2(0u, {a}.x << {c - 32}u)";
                    return $"uvec2({a}.x << {c}u, ({a}.y << {c}u) | ({a}.x >> {32 - c}u))";
                case "u64_shr":
                    if (c >= 64) return "uvec2(0u, 0u)";
                    if (c >= 32) return $"uvec2({a}.y >> {c - 32}u, 0u)";
                    return $"uvec2(({a}.x >> {c}u) | ({a}.y << {32 - c}u), {a}.y >> {c}u)";
                case "i64_shr":
                    if (c >= 64) return $"uvec2(uint(int({a}.y) >> 31), uint(int({a}.y) >> 31))";
                    if (c >= 32) return $"uvec2(uint(int({a}.y) >> {c - 32}), uint(int({a}.y) >> 31))";
                    return $"uvec2(({a}.x >> {c}u) | ({a}.y << {32 - c}u), uint(int({a}.y) >> {c}))";
                default:
                    return $"{shiftFn}({a}, uint({amountExpr}))";
            }
        }

        // Method Calls
        /// <summary>
        /// Emits a method call. A user method with a body becomes a call to its generated GLSL function
        /// (ref arguments pass the caller's alloca directly); otherwise known math names map to the
        /// emulated-f64 helpers or GLSL builtins. Unmapped Scan/Reduce intrinsics throw
        /// <see cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException"/>; any other unmapped call yields 0.
        /// </summary>
        /// <param name="methodCall">The IR method call.</param>
        public virtual void GenerateCode(MethodCall methodCall)
        {
            // Void-returning calls have no result variable - skip Load + Declare
            // for them (Declare("void") would emit `void v_X;` which GLSL
            // rejects with "illegal use of type 'void'"). The fn-call branch
            // below handles void / non-void emission separately.
            Variable? target = null;
            if (!methodCall.Type.IsVoidType)
            {
                target = Load(methodCall);
                Declare(target);
            }

            // Method has an implementation but isn't a recognized intrinsic - emit a
            // real function call. GLSLFunctionGenerator emits a corresponding fn
            // definition at module scope. WebGL's CreateFunctionCodeGenerator does
            // not register methods in a kernel-side HelperMethods inline map (unlike
            // WebGPU rc.13 / rc.15 which inline at codegen time), so without this
            // branch every non-intrinsic call silent-zeros via the unmapped
            // fallback below. The branch handles simple int helpers correctly;
            // complex bodies (multi-arg ref outputs, type mismatches at
            // intermediate values) remain a known-incomplete feature flagged for a
            // follow-up fn-def codegen pass.
            var glslMethod = methodCall.Target;
            if (glslMethod.HasImplementation
                && !glslMethod.HasFlags(MethodFlags.External)
                && !glslMethod.HasFlags(MethodFlags.Intrinsic))
            {
                var args2 = new StringBuilder();
                for (int i = 0; i < methodCall.Count; i++)
                {
                    if (i > 0) args2.Append(", ");
                    // A `ref`/`out` (inout) argument must be the CALLER's persistent alloca
                    // variable itself, not a fresh AddressSpaceCast snapshot copy of it.
                    // GenerateCode(AddressSpaceCast) emits a one-time "v_N = v_alloca;" copy
                    // and this call's `inout` then updates v_N via GLSL's copy-restore
                    // semantics - but v_N is a dead end: nothing ever copies its post-call
                    // value back into v_alloca, so any LATER read of the alloca (another call
                    // reusing it, or the caller's own code after this call returns) silently
                    // sees the pre-call value. Root-caused 2026-09-22 chasing Blake2b.Compress
                    // appearing to drop its ref h0..h7 write-back entirely - reproduced with a
                    // minimal non-Blake2b repro (a NoInlining helper mirroring G's 4-ref-param
                    // rotating-argument call pattern), confirmed against BOTH the RFC7693 known-
                    // answer test vectors and a from-scratch CPU oracle, so this is a general
                    // call-site bug, not specific to Compress/G. Walk through any
                    // AddressSpaceCast chain to the real Alloca and pass IT directly as the
                    // argument - no snapshot, nothing to lose the write-back through. (An
                    // alternate shape - keep the snapshot as the argument, add an explicit
                    // write-back statement after the call - produces identical output and does
                    // NOT avoid the separate ANGLE loop-hang issue below either; this one is
                    // simpler and was kept.)
                    bool isRefParam = i < glslMethod.Parameters.Count
                        && (glslMethod.Parameters[i].ParameterType is PointerType
                            || glslMethod.Parameters[i].ParameterType is AddressSpaceType);
                    if (isRefParam)
                    {
                        var underlying = methodCall[i].Resolve();
                        while (underlying is AddressSpaceCast asc)
                            underlying = asc.Value.Resolve();
                        if (underlying is Alloca allocaArg)
                        {
                            args2.Append(Load(allocaArg));
                            continue;
                        }
                    }
                    args2.Append(Load(methodCall[i]));
                }
                if (methodCall.Type.IsVoidType)
                {
                    AppendLine($"{GLSLFunctionGenerator.GetMethodName(glslMethod)}({args2});");
                }
                else
                {
                    AppendLine($"{target} = {GLSLFunctionGenerator.GetMethodName(glslMethod)}({args2});");
                }
                return;
            }

            // Built-in math mapped BY NAME - only for calls that are NOT a user method with a
            // body. This used to run first, so a [NoInlining] helper whose name merely CONTAINED
            // Sin/Exp/Log/Abs/Min/Max/Sign/Round/Pow/Tan/Mix (SinglePass, Absorb, LogEntry,
            // Signature, a Blake-style "Mix") was replaced by the GLSL builtin - for a void
            // helper that emitted ` = mix(a, b, c);`, a syntax error; for a non-void one, a
            // silently wrong value. Same order as the WGSL helper and kernel generators.
            string name = methodCall.Target.Name;

            if (Backend.EnableF64Emulation && methodCall.Count > 0 && methodCall[0].BasicValueType == BasicValueType.Float64)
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
            // XMath.RoundAwayFromZero (x - trunc(x) is exact, so a .5 tie is detected exactly).
            if (methodCall.Count == 1 && name.Contains("RoundAwayFromZero"))
            {
                var x = Load(methodCall[0]);
                AppendLine($"{target} = (abs({x} - trunc({x})) >= 0.5) ? trunc({x}) + sign({x}) : trunc({x});");
                return;
            }
            // XMath.IEEERemainder: x - y * RoundToEven(x / y).
            if (methodCall.Count == 2 && name.Contains("IEEERemainder"))
            {
                var x = Load(methodCall[0]);
                var y = Load(methodCall[1]);
                AppendLine($"{target} = {x} - {y} * roundEven({x} / {y});");
                return;
            }

            string? glslFunc = name switch
            {
                var n when n.Contains("Rsqrt") => "inversesqrt",
                var n when n.Contains("Rcp") => "rcp_custom",
                var n when n.Contains("Asin") => "asin",
                var n when n.Contains("Acos") => "acos",
                var n when n.Contains("Atan2") => "atan",
                var n when n.Contains("Atan") => "atan",
                var n when n.Contains("Sinh") => "sinh",
                var n when n.Contains("Cosh") => "cosh",
                var n when n.Contains("Tanh") => "tanh",
                var n when n.Contains("FusedMultiplyAdd") => "fma_custom",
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
                var n when n.Contains("Round") => "roundEven", // GLSL round() leaves a .5 tie to the implementation
                var n when n.Contains("Truncate") => "trunc",
                var n when n.Contains("Lerp") || n.Contains("Mix") => "mix",
                _ => null
            };

            if (glslFunc != null)
            {
                if (glslFunc == "rcp_custom" && methodCall.Count == 1)
                {
                    AppendLine($"{target} = 1.0 / {Load(methodCall[0])};");
                    return;
                }
                // MathF.Sqrt / Math.Sqrt reached as a call: correctly rounded on f32, as the SqrtF value
                if (glslFunc == "sqrt" && methodCall.Count == 1 && CorrectlyRoundedF32 && TypeGenerator[methodCall[0].Type] == "float")
                {
                    AppendLine($"{target} = _f32_sqrt_rn({Load(methodCall[0])});");
                    return;
                }
                if (glslFunc == "fma_custom" && methodCall.Count == 3)
                {
                    var a = Load(methodCall[0]); var b = Load(methodCall[1]); var c = Load(methodCall[2]);
                    AppendLine($"{target} = {a} * {b} + {c};");
                    return;
                }

                var args = new StringBuilder();
                for (int i = 0; i < methodCall.Count; i++)
                {
                    if (i > 0) args.Append(", ");
                    args.Append(Load(methodCall[i]));
                }
                AppendLine($"{target} = {glslFunc}({args});");
                return;
            }


            // In-kernel GROUP/WARP scan & reduce intrinsics (Group.ExclusiveScan / InclusiveScan /
            // AllReduce / Reduce and the warp variants) require the group's threads to communicate
            // within a single dispatch - i.e. shared memory + barriers. WebGL's Transform-Feedback
            // vertex model has neither (each invocation is independent, no shared workgroup storage),
            // so these are STRUCTURALLY impossible in-kernel. Falling through to the silent-zero stub
            // below would make `GroupExtensions.ExclusiveScan(...)` return 0 for every thread -
            // exactly the "silent zeros that users trust as correct" failure the atomic/barrier paths
            // above refuse. Throw a typed, actionable error instead. (Host-level CreateScan /
            // CreateReduction DO work on WebGL - they orchestrate multiple dispatches with the draw-call
            // boundary as the barrier and global ping-pong buffers - so consumers should use those.)
            var unmappedName = methodCall.Target.Name ?? string.Empty;
            if (unmappedName.Contains("Scan") || unmappedName.Contains("Reduce"))
            {
                throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                    feature: $"in-kernel group/warp op '{unmappedName}'",
                    backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                    remediation: "WebGL2 Transform-Feedback vertex shaders have no shared workgroup " +
                        "memory or barriers, so in-kernel group/warp scan & reduce cannot run. Use the " +
                        "host-level accelerator.CreateScan(...) / CreateReduction(...) / Reduce(...) (multi-dispatch, " +
                        "WebGL-supported), or declare RequiresSharedMemory = true on " +
                        "AcceleratorRequirements to filter WebGL at selection time.");
            }

            // Nothing implements the call: fail loudly instead of the zero this used to emit (see the WGSL generator;
            // Data 2026-11-18). Test: Kernel_CallingAMethodWithoutBody_FailsLoudly.
            throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                feature: $"call to '{methodCall.Target.Name}'",
                backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                remediation: "The method has no IL body and no intrinsic or remapping implements it, so no device can run it. Use a method with "
                        + "a body, or report the missing intrinsic / remap (System.Math / MathF members are remapped: see "
                        + "RemappedIntrinsics). Velocity, Wasm, CUDA and OpenCL refuse such a kernel too.");
        }

        // Casts
        /// <summary>Emits a plain copy of the integer as the pointer value.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(IntAsPointerCast value)
        {
            var target = Load(value); var source = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {source}; // intAsPtr");
        }

        /// <summary>Refuses the kernel: an address is a number here only where LowerPointerArithmetic knows the buffer or array it belongs to.</summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(PointerAsIntCast value) =>
            throw SpawnDev.ILGPU.UnsupportedKernelFeatureException.PointerAsNumber(global::ILGPU.Runtime.AcceleratorType.WebGL);

        /// <summary>
        /// Refuses the kernel: GLSL has no pointers. What pointers can do here has become an index, a field or a shift before (LowerPointerArithmetic); a copy of
        /// the address, as emitted until 5.4.97, gave wrong numbers without a word.
        /// </summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(PointerCast value) =>
            throw SpawnDev.ILGPU.UnsupportedKernelFeatureException.PointerCast(global::ILGPU.Runtime.AcceleratorType.WebGL, $"{value.SourceElementType}", $"{value.TargetElementType}");

        /// <summary>Emits a plain copy; GLSL has no address spaces.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(AddressSpaceCast value)
        {
            var target = Load(value); var source = Load(value.Value);
            Declare(target);
            AppendLine($"{target} = {source}; // addrSpaceCast");
        }

        /// <summary>
        /// Emits a bit reinterpretation from float to integer: <c>floatBitsToInt</c>, or the emulation encoder
        /// (f64 to IEEE bits, f16, bf16, FP8, FP4) so emulated types yield their real bit pattern.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(FloatAsIntCast value)
        {
            var target = Load(value); var source = Load(value.Value);
            Declare(target);
            // Emulated f64 is a Dekker vec2 (or Ozaki vec4) — NOT the IEEE 754 bit pattern. Using
            // floatBitsToInt on it yields an ivec2 of the WRONG (Dekker) bits and mismatches the
            // uvec2 ulong target (e.g. ExtractRadixBits<double>'s FloatAsInt). Convert via the
            // emulation helper f64_to_ieee754_bits -> uvec2(lo, hi) instead.
            if (Backend.EnableF64Emulation && value.Value.BasicValueType == BasicValueType.Float64)
                AppendLine($"{target} = f64_to_ieee754_bits({source});");
            else if (value.Value.BasicValueType == BasicValueType.Float16)
                // Emulated Half is a GLSL `float` (f32-widened), NOT the IEEE f16 bit pattern. Using
                // floatBitsToInt on it yields the 32-bit f32 bits, mismatching the 16-bit ushort target
                // that FloatAsInt(Half) (= Half.RawValue) promises (e.g. ExtractRadixBits<Half>'s
                // FloatAsInt). Compress back to the 16-bit f16 pattern via the emulation helper. Parallel
                // to the Float64 case above.
                AppendLine($"{target} = int(_f32_to_f16({source}));");
            else if (value.Value.BasicValueType == BasicValueType.BFloat16)
                // Emulated bf16 is a GLSL `float`; FloatAsInt(bf16) must yield the 16-bit bf16
                // pattern (AscendingBFloat16 radix sort, NumBits=16), not floatBitsToInt of the
                // widened f32. Compress via _f32_to_bf16, parallel to the Half case above.
                AppendLine($"{target} = int(_f32_to_bf16({source}));");
            else if (value.Value.BasicValueType == BasicValueType.Float8E4M3)
                // Emulated FP8 is a GLSL `float`; FloatAsInt(fp8) must yield the 8-bit FP8 pattern
                // (AscendingFloat8E4M3 radix sort, NumBits=8), not floatBitsToInt of the widened
                // f32. Compress via _f32_to_e4m3, parallel to the bf16 case above.
                AppendLine($"{target} = int(_f32_to_e4m3({source}));");
            else if (value.Value.BasicValueType == BasicValueType.Float8E5M2)
                AppendLine($"{target} = int(_f32_to_e5m2({source}));");
            else if (value.Value.BasicValueType == BasicValueType.Float4E2M1)
                // Emulated FP4 is a GLSL `float`; FloatAsInt(fp4) must yield the 4-bit FP4 pattern
                // (low nibble; AscendingFloat4E2M1 radix sort, NumBits=4), not floatBitsToInt of the
                // widened f32. Compress via _f32_to_e2m1, parallel to the FP8 case above.
                AppendLine($"{target} = int(_f32_to_e2m1({source}));");
            else
                AppendLine($"{target} = floatBitsToInt({source});");
        }

        /// <summary>
        /// Emits a bit reinterpretation from integer to float: <c>intBitsToFloat</c>, or the emulation decoder
        /// (f64 from IEEE bits, f16, bf16, FP8, FP4) for emulated float types.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(IntAsFloatCast value)
        {
            var target = Load(value); var source = Load(value.Value);
            Declare(target);
            // Reverse: reconstruct the emulated f64 (Dekker vec2 / Ozaki vec4) from the IEEE uvec2 bits.
            if (Backend.EnableF64Emulation && value.BasicValueType == BasicValueType.Float64)
                AppendLine($"{target} = f64_from_ieee754_bits({source}.x, {source}.y);");
            else if (value.BasicValueType == BasicValueType.Float16)
                // Reverse: expand a 16-bit f16 bit pattern (held in the low 16 bits of the int source)
                // into the emulated Half = GLSL `float`. intBitsToFloat would interpret the pattern as
                // 32-bit f32 bits, which is wrong. Parallel to the Float64 case above.
                AppendLine($"{target} = _f16_to_f32(uint({source}));");
            else if (value.BasicValueType == BasicValueType.BFloat16)
                // Reverse for bf16: expand the low-16 bf16 pattern to the emulated GLSL `float`.
                // Defensive - no IntAsFloat->BFloat16 frontend overload today.
                AppendLine($"{target} = _bf16_to_f32(uint({source}));");
            else if (value.BasicValueType == BasicValueType.Float8E4M3)
                // Reverse for FP8: expand the low-8 FP8 pattern to the emulated GLSL `float`.
                // Defensive - no IntAsFloat->Float8 frontend overload today.
                AppendLine($"{target} = _e4m3_to_f32(uint({source}));");
            else if (value.BasicValueType == BasicValueType.Float8E5M2)
                AppendLine($"{target} = _e5m2_to_f32(uint({source}));");
            else if (value.BasicValueType == BasicValueType.Float4E2M1)
                // Reverse for FP4: expand the low-nibble FP4 pattern to the emulated GLSL `float`.
                // Defensive - no IntAsFloat->Float4 frontend overload today.
                AppendLine($"{target} = _e2m1_to_f32(uint({source}));");
            else
                AppendLine($"{target} = intBitsToFloat({source});");
        }

        // Atomics & Barriers — not supported in WebGL2 vertex shaders.
        // MUST throw at compile time - silent zeros produce wrong results
        // that users trust as correct. No silent garbage.
        /// <summary>Always throws: WebGL2 vertex shaders have no atomic operations.</summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(GenericAtomic value)
        {
            throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                feature: $"Atomic.{value.Kind}",
                backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                remediation: "WebGL2 vertex shaders have no atomic operations. Use WebGPU, Wasm, or a desktop backend. " +
                    "Consumers can declare RequiresAtomics = true on AcceleratorRequirements to filter WebGL at selection time.");
        }

        /// <summary>Always throws: WebGL2 vertex shaders have no atomic operations.</summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(AtomicCAS value)
        {
            throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                feature: "Atomic.CompareExchange",
                backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                remediation: "WebGL2 vertex shaders have no atomic operations. Use WebGPU, Wasm, or a desktop backend. " +
                    "Consumers can declare RequiresAtomics = true on AcceleratorRequirements to filter WebGL at selection time.");
        }

        /// <summary>
        /// A memory fence needs no code: it orders this thread's memory operations as other threads see them, and no
        /// thread of a WebGL2 dispatch sees another's writes (stores land after the draw). Emits only a comment.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(MemoryBarrier value)
        {
            AppendLine("// memoryBarrier not supported in WebGL2 TF shaders");
        }

        /// <summary>
        /// Always throws: <c>Group.BarrierPopCount</c> / <c>BarrierAnd</c> / <c>BarrierOr</c> combine a value across
        /// the group, which needs shared memory and a barrier - WebGL2 vertex shaders have neither. (Until 2026-10-13
        /// this emitted a comment, and the kernel silently read an unset result.)
        /// </summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(PredicateBarrier value)
        {
            throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                feature: $"Group.Barrier{value.Kind}",
                backend: global::ILGPU.Runtime.AcceleratorType.WebGL,
                remediation: "WebGL2 vertex shaders have no shared memory or barriers, so a group-wide predicate " +
                    "barrier cannot run. Use WebGPU, Wasm, or a desktop backend. Consumers can declare " +
                    "RequiresBarriers = true on AcceleratorRequirements to filter WebGL at selection time.");
        }

        // Warp operations: a WebGL warp is one thread (WarpSize = 1, LaneIdx = 0), so a warp broadcast or shuffle
        // reads the thread's own value, which is exactly the result on a one-lane warp.
        /// <summary>
        /// A broadcast is the thread's own value: exact on a one-lane warp, and in the one-thread group the kernel is
        /// allowed to run in. <c>Group.Broadcast</c> is recorded as a group feature: a launch with a larger group refuses
        /// the kernel (until 2026-12-01 every thread got its own value).
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(Broadcast value)
        {
            if (value.Kind == BroadcastKind.GroupLevel)
                NoteGroupFeature("Group.Broadcast");
            var target = Load(value);
            var source = Load(value.Variable);
            Declare(target);
            AppendLine($"{target} = {source}; // broadcast fallback");
        }

        /// <summary>WebGL has no warps; emits a copy of the thread's own value.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(WarpShuffle value)
        {
            var target = Load(value);
            var source = Load(value.Variable);
            Declare(target);
            AppendLine($"{target} = {source}; // shuffle fallback");
        }

        /// <summary>WebGL has no warps; emits a copy of the thread's own value.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(SubWarpShuffle value)
        {
            var target = Load(value);
            var source = Load(value.Variable);
            Declare(target);
            AppendLine($"{target} = {source}; // subShuffle fallback");
        }

        // Debug/IO
        /// <summary>Debug assertions are dropped; emits nothing.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(DebugAssertOperation value) { }
        /// <summary>Kernel output (printf-style) is not supported; emits nothing.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(WriteToOutput value) { }

        // Other
        /// <summary>Emits a select: <c>t = cond ? trueValue : falseValue;</c>.</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(Predicate value)
        {
            SpawnDev.ILGPU.CodeGen.ChosenAddresses.Refuse(value, global::ILGPU.Runtime.AcceleratorType.WebGL);
            var target = Load(value);
            var cond = Load(value.Condition);
            var trueVal = Load(value.TrueValue);
            var falseVal = Load(value.FalseValue);
            Declare(target);
            // WebGL rejects ?: on a structure ("ternary operator is not allowed for structures in ESSL 1.0 and webgl"):
            // the Ieee double is the struct emu_f64i, selected word by word.
            if (Backend.UseIeeeF64Emulation && Backend.IsF64Type(TypeGenerator[value.Type]))
            {
                AppendLine($"{target} = f64_select({cond}, {trueVal}, {falseVal});");
                return;
            }
            AppendLine($"{target} = {cond} ? {trueVal} : {falseVal};");
        }

        /// <summary>
        /// Always throws: the length of dynamic shared memory (WebGL has no shared memory; this emitted 0).
        /// </summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(DynamicMemoryLengthValue value) =>
            throw SharedMemoryUnsupported("SharedMemory.GetDynamic (dynamic shared memory)");

        /// <summary>Refuses the kernel: GLSL has no addresses to align.</summary>
        /// <param name="value">The IR value.</param>
        /// <exception cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException">Always.</exception>
        public virtual void GenerateCode(AlignTo value) =>
            throw SpawnDev.ILGPU.UnsupportedKernelFeatureException.AlignTo(global::ILGPU.Runtime.AcceleratorType.WebGL);

        /// <summary>Binds the result to the source view (AsAligned is a compile-time hint; nothing is emitted).</summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(AsAligned value)
        {
            // AsAligned is a compile-time alignment hint - the runtime view is unchanged, so alias
            // the result to the source view (no new declaration). The old Declare(target) + assign
            // mis-handled the VIEW result and left an undeclared identifier in the GLSL (WebGL
            // "'v_N' : undeclared identifier" compile error). Mirrors the WGSL AsAligned fix.
            var source = Load(value.Source);
            Bind(value, source);
        }

        /// <summary>
        /// Inline PTX (<c>CudaAsm.Emit</c>) cannot run here: throws <see cref="UnsupportedKernelFeatureException"/>. A block
        /// behind <c>if (CudaAsm.IsSupported)</c> never gets here (BrowserAcceleratorSpecializer folds the condition and the
        /// branch is removed); this one is unguarded. It used to emit nothing: the kernel ran without it, wrong values.
        /// </summary>
        /// <param name="value">The IR value.</param>
        public virtual void GenerateCode(LanguageEmitValue value) =>
            throw UnsupportedKernelFeatureException.InlinePtx(global::ILGPU.Runtime.AcceleratorType.WebGL, Method?.Name);

        /// <summary>
        /// Emits code for a throw: GLSL has no exceptions, so it writes a comment and a <c>return</c> (with the
        /// return type's default value for non-void functions) so every code path returns.
        /// </summary>
        /// <param name="value">The throwing IR value.</param>
        public virtual void GenerateThrow(Value value)
        {
            AppendLine($"// [GLSL] Throw encountered: {value} (Ignored/Unreachable)");
            // For non-void functions, return a typed default value
            // so GLSL can see all code paths return correctly.
            var returnType = TypeGenerator[Method.ReturnType];
            if (returnType == "void")
                AppendLine("return;");
            else
                AppendLine($"return {GetDefaultValue(returnType)};");
        }

        #endregion

        #region Math Intrinsics

        /// <summary>
        /// The emulation-library prefix for a Math.Abs/Min/Max intrinsic whose operands are an
        /// EMULATED 64-bit type ("f64" for double, "i64"/"u64" for long/ulong), or null for native
        /// types. The GLSL builtins work per component of the vec2/vec4/uvec2 representation, so
        /// Math.Abs(double) of hi = 12345679, lo = -0.25 gave 12345679.25 and Math.Min(long, long)
        /// compared the two 32-bit words independently.
        /// </summary>
        private static string? Emulated64Prefix(WebGLBackend backend, GLSLCodeGenerator cg, MethodCall mc)
        {
            string type = cg.TypeGenerator[mc.Type];
            if (backend.IsF64Type(type))
                return "f64";
            if (backend.EnableI64Emulation && type == "uvec2")
                return (mc.Target.Source as System.Reflection.MethodInfo)?.ReturnType == typeof(ulong) ? "u64" : "i64";
            return null;
        }

        /// <summary>
        /// Intrinsic handler for Abs: emits <c>f64_abs</c> / <c>i64_abs</c> for emulated 64-bit operands, a plain copy
        /// for ulong, otherwise GLSL <c>abs(x)</c>.
        /// </summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateAbs(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var o = cg.LoadIntrinsicValue(mc[0].Resolve());
                cg.Declare(t);
                string? emu = Emulated64Prefix(backend, cg, mc);
                if (emu == "u64") cg.AppendLine($"{t} = {o};"); // |ulong| is itself
                else if (emu != null) cg.AppendLine($"{t} = {emu}_abs({o});");
                else cg.AppendLine($"{t} = abs({o});");
            }
        }

        /// <summary>Intrinsic handler for Sign: emits the emulated-f64 helper for emulated doubles, otherwise GLSL <c>sign(x)</c>.</summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateSign(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(backend, cg, value, "Sign")) return;
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var o = cg.LoadIntrinsicValue(mc[0].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = sign({o});");
            }
        }

        /// <summary>
        /// Intrinsic handler for Round: emits the emulated-f64 helper for emulated doubles, otherwise GLSL
        /// <c>roundEven(x)</c> so halves round to even like Math.Round.
        /// </summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateRound(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(backend, cg, value, "Round")) return;
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var o = cg.LoadIntrinsicValue(mc[0].Resolve());
                cg.Declare(t);
                // Math.Round / MathF.Round round halves to EVEN; GLSL ES round() leaves the
                // direction of a .5 to the implementation, roundEven() does not.
                cg.AppendLine($"{t} = roundEven({o});");
            }
        }

        /// <summary>Intrinsic handler for Truncate: emits the emulated-f64 helper for emulated doubles, otherwise GLSL <c>trunc(x)</c>.</summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateTruncate(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(backend, cg, value, "Truncate")) return;
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var o = cg.LoadIntrinsicValue(mc[0].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = trunc({o});");
            }
        }

        /// <summary>Intrinsic handler for Atan2(y, x): emits the emulated-f64 helper for emulated doubles, otherwise GLSL <c>atan(y, x)</c>.</summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateAtan2(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(backend, cg, value, "Atan2")) return;
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var y = cg.LoadIntrinsicValue(mc[0].Resolve());
                var x = cg.LoadIntrinsicValue(mc[1].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = atan({y}, {x});");
            }
        }

        /// <summary>
        /// Intrinsic handler for Max: emits the <c>f64_max</c> / <c>i64_max</c> / <c>u64_max</c> emulation helper
        /// for emulated 64-bit operands, otherwise GLSL <c>max(a, b)</c>.
        /// </summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateMax(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var a = cg.LoadIntrinsicValue(mc[0].Resolve());
                var b = cg.LoadIntrinsicValue(mc[1].Resolve());
                cg.Declare(t);
                string? emu = Emulated64Prefix(backend, cg, mc);
                cg.AppendLine(emu != null ? $"{t} = {emu}_max({a}, {b});" : $"{t} = max({a}, {b});");
            }
        }

        /// <summary>
        /// Intrinsic handler for Min: emits the <c>f64_min</c> / <c>i64_min</c> / <c>u64_min</c> emulation helper
        /// for emulated 64-bit operands, otherwise GLSL <c>min(a, b)</c>.
        /// </summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateMin(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var a = cg.LoadIntrinsicValue(mc[0].Resolve());
                var b = cg.LoadIntrinsicValue(mc[1].Resolve());
                cg.Declare(t);
                string? emu = Emulated64Prefix(backend, cg, mc);
                cg.AppendLine(emu != null ? $"{t} = {emu}_min({a}, {b});" : $"{t} = min({a}, {b});");
            }
        }

        /// <summary>Intrinsic handler for Pow: emits the emulated-f64 helper for emulated doubles, otherwise GLSL <c>pow(base, exponent)</c>.</summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GeneratePow(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(backend, cg, value, "Pow")) return;
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var b = cg.LoadIntrinsicValue(mc[0].Resolve());
                var e = cg.LoadIntrinsicValue(mc[1].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = pow({b}, {e});");
            }
        }

        /// <summary>Intrinsic handler for Clamp: emits the emulated-f64 helper for emulated doubles, otherwise GLSL <c>clamp(v, min, max)</c>.</summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateClamp(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(backend, cg, value, "Clamp")) return;
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var v = cg.LoadIntrinsicValue(mc[0].Resolve());
                var mn = cg.LoadIntrinsicValue(mc[1].Resolve());
                var mx = cg.LoadIntrinsicValue(mc[2].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = clamp({v}, {mn}, {mx});");
            }
        }

        /// <summary>
        /// Intrinsic handler for FusedMultiplyAdd: emits the emulated-f64 helper for emulated doubles,
        /// otherwise <c>x * y + z</c> (GLSL ES 3.0 has no fma builtin, so this is not a single rounding).
        /// </summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateFusedMultiplyAdd(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (TryEmitEmulatedF64Intrinsic(backend, cg, value, "FusedMultiplyAdd")) return;
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var x = cg.LoadIntrinsicValue(mc[0].Resolve());
                var y = cg.LoadIntrinsicValue(mc[1].Resolve());
                var z = cg.LoadIntrinsicValue(mc[2].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = {x} * {y} + {z};");
            }
        }

        /// <summary>Intrinsic handler for a reciprocal square root call: emits GLSL <c>inversesqrt(x)</c>.</summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateRsqrt(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var o = cg.LoadIntrinsicValue(mc[0].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = inversesqrt({o});");
            }
        }

        /// <summary>Intrinsic handler for a reciprocal call: emits <c>t = 1.0 / x;</c>.</summary>
        /// <param name="backend">The WebGL backend.</param>
        /// <param name="cg">The code generator to emit into.</param>
        /// <param name="value">The intrinsic <see cref="MethodCall"/>; other values are ignored.</param>
        public static void GenerateRcp(WebGLBackend backend, GLSLCodeGenerator cg, Value value)
        {
            if (value is MethodCall mc)
            {
                var t = cg.LoadIntrinsicValue(value);
                var o = cg.LoadIntrinsicValue(mc[0].Resolve());
                cg.Declare(t);
                cg.AppendLine($"{t} = 1.0 / {o};");
            }
        }

        #endregion
    }
}
