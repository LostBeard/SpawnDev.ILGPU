// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CodeGenerator.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Diagnostics.CodeAnalysis;

namespace ILGPU.Frontend
{
    /// <summary>
    /// Represents an IR code generator for .Net methods.
    /// </summary>
    /// <remarks>Members of this class are not thread safe.</remarks>
    sealed partial class CodeGenerator
    {
        #region Instance

        private readonly Block.CFGBuilder cfgBuilder;
        private readonly HashSet<VariableRef> variables = new HashSet<VariableRef>();
        private readonly Dictionary<VariableRef, (TypeNode, ConvertFlags)>
            variableTypes =
            new Dictionary<VariableRef, (TypeNode, ConvertFlags)>();

        /// <summary>
        /// Constructs a new code generator.
        /// </summary>
        /// <param name="frontend">The current frontend instance.</param>
        /// <param name="context">The parent IR context.</param>
        /// <param name="methodBuilder">The current method builder.</param>
        /// <param name="disassembledMethod">
        /// The corresponding disassembled method.
        /// </param>
        /// <param name="compilationStackLocation">The source location.</param>
        /// <param name="detectedMethods">The set of newly detected methods.</param>
        public CodeGenerator(
            ILFrontend frontend,
            IRContext context,
            Method.Builder methodBuilder,
            DisassembledMethod disassembledMethod,
            CompilationStackLocation compilationStackLocation,
            Dictionary<MethodBase, CompilationStackLocation> detectedMethods)
        {
            Frontend = frontend;
            Context = context;
            DisassembledMethod = disassembledMethod;
            CompilationStackLocation = compilationStackLocation;
            DetectedMethods = detectedMethods;

            cfgBuilder = new Block.CFGBuilder(this, methodBuilder);
            EntryBlock = cfgBuilder.EntryBlock;
            Location = disassembledMethod.FirstLocation;

            SSABuilder = SSABuilder<VariableRef>.Create(
                methodBuilder,
                cfgBuilder.Blocks);

            SetupVariables();

            // NB: Initialized during GenerateCode.
            Block = Utilities.InitNotNullable<Block>();
        }

        /// <summary>
        /// Setups all parameter and local bindings.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2026",
            Justification = TrimmingAnnotations.ILFrontend)]
        private void SetupVariables()
        {
            var builder = EntryBlock.Builder;
            // For non-capturing lambdas: skip 'this' entirely (offset=1)
            // For capturing lambdas: process arg 0 as captures struct
            //   (offset=0). GetParameterOffset() returns 1 so declared
            //   params map to VariableRef(1, 2, ...) and VariableRef(0)
            //   is reserved for the captures struct.
            // For static methods: no 'this' (offset=0)
            bool isCapturingLambda = Method.IsCapturingLambda();
            LambdaArgumentOffset =
                Method.IsNotCapturingLambda() ? 1 : 0;

            // Check for SSA variables
            var usedLocals = new HashSet<int>();
            for (int i = 0, e = DisassembledMethod.Count; i < e; ++i)
            {
                var instruction = DisassembledMethod[i];
                switch (instruction.InstructionType)
                {
                    case ILInstructionType.Ldarga:
                        variables.Add(new VariableRef(
                            instruction.GetArgumentAs<int>() - LambdaArgumentOffset,
                            VariableRefType.Argument));
                        break;
                    case ILInstructionType.Ldloca:
                        variables.Add(new VariableRef(
                            instruction.GetArgumentAs<int>(),
                            VariableRefType.Local));
                        usedLocals.Add(instruction.GetArgumentAs<int>());
                        break;
                    case ILInstructionType.Ldloc:
                    case ILInstructionType.Stloc:
                        usedLocals.Add(instruction.GetArgumentAs<int>());
                        break;
                }
            }

            // Initialize params — regular instance methods get a 'this' pointer
            if (!Method.IsStatic && !Method.IsNotCapturingLambda()
                && !isCapturingLambda)
            {
                var declaringType = builder.CreateType(
                    Method.DeclaringType.AsNotNull());
                declaringType = builder.CreatePointerType(
                    declaringType,
                    MemoryAddressSpace.Generic);
                var paramRef = new VariableRef(0, VariableRefType.Argument);
                EntryBlock.SetValue(
                    paramRef,
                    MethodBuilder.InsertParameter(declaringType, "this"));
                variableTypes[paramRef] = (declaringType, ConvertFlags.None);
            }

            // Add the method's declared parameters
            var methodParameters = Method.GetParameters();
            var parameterOffset = Method.GetParameterOffset();
            for (int i = 0, e = methodParameters.Length; i < e; ++i)
            {
                var parameter = methodParameters[i];
                var paramType = builder.CreateType(parameter.ParameterType);
                Value ssaValue = MethodBuilder.AddParameter(paramType, parameter.Name);
                var argRef = new VariableRef(
                    i + parameterOffset,
                    VariableRefType.Argument);
                if (variables.Contains(argRef))
                {
                    // Address was taken... emit a temporary alloca and store
                    // the argument value to it
                    var alloca = CreateTempAlloca(paramType);
                    builder.CreateStore(
                        Location,
                        alloca,
                        ssaValue);
                    ssaValue = alloca;
                }
                EntryBlock.SetValue(argRef, ssaValue);
                variableTypes[argRef] = (
                    paramType,
                    parameter.ParameterType.ToTargetUnsignedFlags());
            }

            // For capturing lambdas: add the captures struct as the LAST
            // IR parameter (after declared params). This keeps the index
            // parameter at IR position 0 so KernelParamOffset works
            // correctly. The struct is mapped to VariableRef(0, Argument)
            // so that ldarg.0 in the IL loads it for field access.
            if (isCapturingLambda)
            {
                var captureType = builder.CreateType(
                    Method.DeclaringType.AsNotNull());
                var capturesParam = MethodBuilder.AddParameter(
                    captureType, "captures");
                var paramRef = new VariableRef(0, VariableRefType.Argument);
                EntryBlock.SetValue(paramRef, capturesParam);
                variableTypes[paramRef] = (captureType, ConvertFlags.None);
            }

            // Initialize locals
            var localVariables = Method.GetMethodBody().AsNotNull().LocalVariables;
            for (int i = 0, e = localVariables.Count; i < e; ++i)
            {
                // A variable of code that never runs (see TypeTests) can have any type
                if (!usedLocals.Contains(i))
                    continue;
                var variable = localVariables[i];
                var variableType = builder.CreateType(variable.LocalType);
                if (variable.LocalType.IsPointer &&
                    variable.LocalType.GetElementType() is { } elementType &&
                    elementType != typeof(void))
                {
                    pointerVariables[i] = elementType;
                }
                var localRef = new VariableRef(i, VariableRefType.Local);
                Value initValue = builder.CreateNull(
                    Location,
                    variableType);
                if (variables.Contains(localRef))
                {
                    // Address was taken... emit a temporary alloca and store
                    // an empty value to it
                    var alloca = CreateTempAlloca(variableType);
                    builder.CreateStore(
                        Location,
                        alloca,
                        initValue);
                    initValue = alloca;
                }

                EntryBlock.SetValue(localRef, initValue);
                variableTypes[localRef] = (
                    variableType,
                    variable.LocalType.ToTargetUnsignedFlags());
            }
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the set of detected methods.
        /// </summary>
        private Dictionary<MethodBase, CompilationStackLocation> DetectedMethods { get; }

        /// <summary>
        /// Returns the associated frontend.
        /// </summary>
        public ILFrontend Frontend { get; }

        /// <summary>
        /// Returns the current IR context.
        /// </summary>
        public IRContext Context { get; }

        /// <summary>
        /// Returns the current type context.
        /// </summary>
        public IRTypeContext TypeContext => Context.TypeContext;

        /// <summary>
        /// Returns the current method builder.
        /// </summary>
        public Method.Builder MethodBuilder => SSABuilder.MethodBuilder;

        /// <summary>
        /// Returns the current disassembled method.
        /// </summary>
        public DisassembledMethod DisassembledMethod { get; }

        /// <summary>
        /// Returns the current managed method.
        /// </summary>
        public MethodBase Method => DisassembledMethod.Method;

        /// <summary>
        /// Returns the current SSA builder.
        /// </summary>
        public SSABuilder<VariableRef> SSABuilder { get; }

        /// <summary>
        /// Returns the entry block.
        /// </summary>
        public Block EntryBlock { get; }

        /// <summary>
        /// Gets or sets the source location.
        /// </summary>
        private CompilationStackLocation CompilationStackLocation { get; }

        #endregion

        #region Builder Properties

        /// <summary>
        /// Gets or sets the current block being processing.
        /// </summary>
        private Block Block { get; set; }

        /// <summary>
        /// Returns the current block builder.
        /// </summary>
        private BasicBlock.Builder Builder => Block.Builder;

        /// <summary>
        /// Gets or sets the current location.
        /// </summary>
        private Location Location { get; set; }

        /// <summary>
        /// Gets or sets the offset for load/store argument instructions in a lambda.
        /// This is used to shift arguments because of the unused 'this' argument.
        /// </summary>
        private int LambdaArgumentOffset { get; set; }

        #endregion

        #region Methods

        /// <summary>
        /// Declares a method.
        /// </summary>
        /// <param name="methodBase">The method to declare.</param>
        /// <returns>The declared method.</returns>
        public Method DeclareMethod(MethodBase methodBase)
        {
            Debug.Assert(methodBase != null, "Invalid function to declare");

            // CAUTION: we are calling a thread-safe method on the context. This does
            // not cause any deadlock or synchronization issues since the code-generation
            // engine runs in parallel and does not acquire any other locks on the
            // current IR context.
            var result = Context.Declare(methodBase, out bool created);

            // A callee is declared here but its body is generated later, from the queue: if THIS method fails first, the
            // queue is dropped and the callee would stay declared without a body in the context (5.4.49).
            if (created)
                Frontend.RecordCreatedMethod(result);

            if (created &&
                result.HasImplementation &&
                !DetectedMethods.ContainsKey(methodBase))
            {
                DetectedMethods.Add(
                    methodBase,
                    CompilationStackLocation.Append(Location));
            }
            return result;
        }

        /// <summary>
        /// Creates a temporary alloca for the given type.
        /// </summary>
        /// <param name="type">The type to allocate.</param>
        /// <returns>The created alloca.</returns>
        public ValueReference CreateTempAlloca(TypeNode type) =>
            EntryBlock.Builder.CreateAlloca(
                Location,
                type,
                MemoryAddressSpace.Local);

        /// <summary>
        /// Generates code for the current function.
        /// </summary>
        /// <returns>The created top-level function.</returns>
        public Method GenerateCode()
        {
            // Iterate over all blocks in reverse postorder
            foreach (BasicBlock basicBlock in cfgBuilder.Blocks)
            {
                Block = cfgBuilder[basicBlock];
                Location = basicBlock.Location;

                GenerateCodeForBlock();
            }

            SSABuilder.AssertAllSealed();

            // Ensure that we have a unique exit block
            MethodBuilder.EnsureUniqueExitBlock();

            return MethodBuilder.Method;
        }

        /// <summary>
        /// Returns the index of the first instruction that creates the exception at the end
        /// of a block, or -1 if the block does not end with a throw.
        /// </summary>
        /// <param name="start">The first instruction of the block.</param>
        /// <param name="end">The end of the block.</param>
        private int FindThrow(int start, int end)
        {
            if (end <= start ||
                DisassembledMethod[end - 1].InstructionType != ILInstructionType.Throw)
            {
                return -1;
            }
            // Go back to the place where the stack held nothing of the exception yet
            int index = end - 1;
            for (int missing = 1; missing > 0 && index > start;)
            {
                --index;
                missing += DisassembledMethod[index].PopCount -
                    DisassembledMethod[index].PushCount;
            }
            return index;
        }

        /// <summary>
        /// Generates code for the given block.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void GenerateCodeForBlock()
        {
            if (!SSABuilder.ProcessAndSeal(Block.BasicBlock))
                return;

            int endOffset = Block.InstructionOffset + Block.InstructionCount;
            int throwOffset = FindThrow(Block.InstructionOffset, endOffset);
            for (int i = Block.InstructionOffset; i < endOffset; ++i)
            {
                var instruction = DisassembledMethod[i];
                if (i == throwOffset)
                {
                    Location = instruction.Location;
                    MakeThrow();
                    break;
                }

                nextInstruction = i + 1 < DisassembledMethod.Count
                    ? DisassembledMethod[i + 1]
                    : null;

                // Setup debug information
                Location = instruction.Location;

                // Try to generate code for this instruction
                bool generated;
                try
                {
                    generated = TryGenerateCode(instruction);
                }
                catch (InternalCompilerException)
                {
                    // If we already have an internal compiler exception, re-throw it.
                    throw;
                }
                catch (Exception e)
                {
                    // Wrap generic exceptions with location information.
                    throw CompilationStackLocation.Append(Location).GetException(e);
                }
                if (!generated)
                {
                    throw CompilationStackLocation.Append(Location)
                        .GetNotSupportedException(
                            ErrorMessages.NotSupportedInstruction,
                            instruction,
                            Method.Name);
                }
            }

            // Handle implicit branches to successor blocks
            if (Builder.Terminator is BuilderTerminator builderTerminator)
            {
                Location = DisassembledMethod[endOffset].Location;
                // Verify that implicit branches have one successor only
                Location.Assert(builderTerminator.NumTargets == 1);
                Builder.CreateBranch(
                    Location,
                    builderTerminator.Targets[0]);
            }

            // The successors take the values on the evaluation stack by their positions: a
            // wrong height means a wrong value
            foreach (var successor in Block.BasicBlock.CurrentSuccessors)
            {
                if (cfgBuilder[successor].InitialStackCounter != Block.StackCounter)
                {
                    throw CompilationStackLocation.Append(Location)
                        .GetInvalidOperationException(string.Format(
                            ErrorMessages.InvalidStackHeight,
                            Method.Name,
                            Block.StackCounter,
                            cfgBuilder[successor].InitialStackCounter));
                }
            }

            // Try to seal successor back edges
            SSABuilder.TrySealSuccessors(Block.BasicBlock);
        }

        #endregion

        #region Verification

        /// <summary>
        /// Verifies that the given method is not a .Net-runtime-dependent method.
        /// If it depends on the runtime, this method will throw a
        /// <see cref="NotSupportedException"/>.
        /// </summary>
        /// <param name="method">The method to verify.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void VerifyNotRuntimeMethod(MethodBase method)
        {
            if (method.DeclaringType == null || method.DeclaringType.FullName == null)
                return;
            var @namespace = method.DeclaringType.FullName;
            // Internal unsafe intrinsic methods
            if (@namespace.StartsWith(
                "System.Runtime.CompilerServices",
                StringComparison.OrdinalIgnoreCase))
            {
                return;
            }
            if (NotInsideKernelAttribute.IsDefined(method) ||
                @namespace.StartsWith(
                "System.Runtime",
                StringComparison.OrdinalIgnoreCase) ||
                @namespace.StartsWith(
                    "System.Reflection",
                    StringComparison.OrdinalIgnoreCase))
            {
                throw CompilationStackLocation
                    .Append(Location)
                    .Append(new Method.MethodLocation(method))
                    .GetNotSupportedException(
                        ErrorMessages.NotSupportedRuntimeMethod,
                        method.Name);
            }
        }

        /// <summary>
        /// Verifies a static-field load operation.
        /// </summary>
        /// <param name="field">The static field to load.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void VerifyStaticFieldLoad(FieldInfo field)
        {
            Debug.Assert(field != null && field.IsStatic, "Invalid field");

            bool isInitOnly = (field.Attributes & FieldAttributes.InitOnly) !=
                FieldAttributes.InitOnly;
            if (isInitOnly &&
                Context.Properties.StaticFieldMode < StaticFieldMode.MutableStaticFields)
            {
                throw CompilationStackLocation.Append(Location).GetNotSupportedException(
                    ErrorMessages.NotSupportedLoadOfStaticField,
                    field);
            }
        }

        /// <summary>
        /// Verifies a static-field store operation.
        /// </summary>
        /// <param name="field">The static field to store to.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void VerifyStaticFieldStore(FieldInfo field)
        {
            Debug.Assert(field != null && field.IsStatic, "Invalid field");

            if (Context.Properties.StaticFieldMode
                < StaticFieldMode.IgnoreStaticFieldStores)
            {
                throw CompilationStackLocation.Append(Location).GetNotSupportedException(
                    ErrorMessages.NotSupportedStoreToStaticField,
                    field);
            }
        }

        #endregion

        #region Code Generation

        /// <summary>
        /// Realizes a no-operation instruction.
        /// </summary>
        private static void MakeNop() { }

        /// <summary>
        /// Realizes a trap instruction.
        /// </summary>
        private static void MakeTrap() { }

        /// <summary>
        /// Converts the given value (already loaded) into its corresponding
        /// evaluation-stack representation.
        /// </summary>
        /// <param name="value">The source value to load (already loaded).</param>
        /// <param name="flags">The conversion flags.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private Value LoadOntoEvaluationStack(Value value, ConvertFlags flags)
        {
            Debug.Assert(value != null, "Invalid value to load");

            // Extent small basic types
            switch (value.BasicValueType)
            {
                case BasicValueType.Int8:
                case BasicValueType.Int16:
                    return CreateConversion(
                        value,
                        Builder.GetPrimitiveType(BasicValueType.Int32),
                        flags.ToSourceUnsignedFlags());
                default:
                    return value;
            }
        }

        /// <summary>
        /// Realizes an indirect load instruction.
        /// </summary>
        /// <param name="address">The source address.</param>
        /// <param name="type">The target type.</param>
        /// <param name="flags">The conversion flags.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private Value CreateLoad(
            Value address,
            TypeNode type,
            ConvertFlags flags)
        {
            if (type == null || !address.Type.IsPointerType)
            {
                throw CompilationStackLocation.Append(Location)
                    .GetInvalidOperationException();
            }

            address = CreateConversion(
                address,
                Builder.CreatePointerType(type, MemoryAddressSpace.Generic),
                ConvertFlags.None);
            var value = Builder.CreateLoad(Location, address);
            return LoadOntoEvaluationStack(value, flags);
        }

        /// <summary>
        /// Realizes an indirect store instruction.
        /// </summary>
        /// <param name="address">The target address.</param>
        /// <param name="value">The value to store.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void CreateStore(Value address, Value value)
        {
            if (!address.Type.IsPointerType)
            {
                throw CompilationStackLocation.Append(Location)
                    .GetInvalidOperationException();
            }

            address = CreateConversion(
                address,
                Builder.CreatePointerType(value.Type, MemoryAddressSpace.Generic),
                ConvertFlags.None);
            Builder.CreateStore(Location, address, value);
        }

        /// <summary>
        /// Realizes a duplicate operation.
        /// </summary>
        private void MakeDup() => Block.Dup();

        /// <summary>
        /// Realizes a pop operation.
        /// </summary>
        private void MakePop() => Block.Pop();

        /// <summary>
        /// Realizes an internal load-token operation.
        /// </summary>
        /// <param name="handleValue">The managed handle object.</param>
        private void MakeLoadToken(object handleValue)
        {
            var handle = Builder.CreateRuntimeHandle(
                Location,
                handleValue);
            Block.Push(handle);
        }

        #endregion
    }
}
