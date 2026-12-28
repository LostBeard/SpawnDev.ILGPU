// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityCodeGenerator.Uniforms.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.IL;
using ILGPU.Backends.Velocity.Analyses;
using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Reflection.Emit;

namespace ILGPU.Backends.Velocity
{
    // Values that are the same in every lane (see VelocityLaneShapes).
    //
    // A uniform value has the same content in ALL lanes of its vector, also in the ones that are not active, so an operation
    // that has no form of its own here takes the way of every other one, and the first lane is the value. Integers of 32 and
    // 64 bits and pointers live in a scalar local (scalarLocals), with a vector beside it (locals) if something reads one.
    partial class VelocityCodeGenerator<TILEmitter>
    {
        /// <summary>
        /// Which values are the same in every lane.
        /// </summary>
        private readonly VelocityLaneShapes shapes;

        /// <summary>
        /// The scalar locals of uniform values. A comparison has 0 or 1 in there.
        /// </summary>
        private readonly Dictionary<Value, ILLocal> scalarLocals = new();

        /// <summary>
        /// The old values of scalar phis that the current edge has assigned already.
        /// </summary>
        private readonly Dictionary<Value, ILLocal> intermediateScalars = new();

        /// <summary>
        /// The locals that uniform loads read into.
        /// </summary>
        private readonly Dictionary<Type, ILLocal> loadedLocals = new();

        private static readonly MethodInfo MinInt32 = GetMathMethod(nameof(Math.Min), typeof(int));
        private static readonly MethodInfo MinUInt32 = GetMathMethod(nameof(Math.Min), typeof(uint));
        private static readonly MethodInfo MinInt64 = GetMathMethod(nameof(Math.Min), typeof(long));
        private static readonly MethodInfo MinUInt64 = GetMathMethod(nameof(Math.Min), typeof(ulong));
        private static readonly MethodInfo MaxInt32 = GetMathMethod(nameof(Math.Max), typeof(int));
        private static readonly MethodInfo MaxUInt32 = GetMathMethod(nameof(Math.Max), typeof(uint));
        private static readonly MethodInfo MaxInt64 = GetMathMethod(nameof(Math.Max), typeof(long));
        private static readonly MethodInfo MaxUInt64 = GetMathMethod(nameof(Math.Max), typeof(ulong));

        private static MethodInfo GetMathMethod(string name, Type type) =>
            typeof(Math).GetMethod(name, new Type[] { type, type }).AsNotNull();

        /// <summary>
        /// The type of the scalar local of a uniform value (null: it has a vector only).
        /// </summary>
        private static Type? GetScalarType(TypeNode type) =>
            type switch
            {
                PointerType _ => typeof(long),
                PrimitiveType { BasicValueType: BasicValueType.Int32 } => typeof(int),
                PrimitiveType { BasicValueType: BasicValueType.Int64 } => typeof(long),
                _ => null,
            };

        private static bool HasScalarType(Value value) => GetScalarType(value.Type) is not null;

        /// <summary>
        /// Returns true if the value is computed as a scalar.
        /// </summary>
        private bool EmitsScalar(Value value)
        {
            if (!shapes.IsUniform(value))
                return false;
            if (value is CompareValue compare)
                return IsInteger(compare.Left) && IsInteger(compare.Right);
            if (!HasScalarType(value))
                return false;
            return value switch
            {
                PhiValue _ => true,
                Load _ => true,
                GridIndexValue _ => true,
                GridDimensionValue _ => true,
                GroupDimensionValue _ => true,
                PointerCast _ => true,
                AddressSpaceCast _ => true,
                AsAligned _ => true,
                LoadFieldAddress _ => true,
                IntAsPointerCast cast => IsInteger(cast.Value),
                PointerAsIntCast cast => GetScalarType(cast.Type) == typeof(long),
                LoadElementAddress address => IsInteger(address.Offset) &&
                    !address.Source.Type.As<AddressSpaceType>(address)
                        .ElementType.BasicValueType.IsPackedNibble(),
                GetField field => !field.FieldSpan.HasSpan,
                ConvertValue convert =>
                    IsInteger(convert.Value) || IsNarrowIntegerLoad(convert.Value),
                UnaryArithmeticValue unary =>
                    unary.Kind == UnaryArithmeticKind.Neg ||
                    unary.Kind == UnaryArithmeticKind.Not,
                BinaryArithmeticValue binary => IsInteger(binary.Left) &&
                    IsInteger(binary.Right) &&
                    binary.Kind switch
                    {
                        BinaryArithmeticKind.Add => true,
                        BinaryArithmeticKind.Sub => true,
                        BinaryArithmeticKind.Mul => true,
                        BinaryArithmeticKind.And => true,
                        BinaryArithmeticKind.Or => true,
                        BinaryArithmeticKind.Xor => true,
                        BinaryArithmeticKind.Shl => true,
                        BinaryArithmeticKind.Shr => true,
                        BinaryArithmeticKind.Min => true,
                        BinaryArithmeticKind.Max => true,
                        // (a division by zero throws as a scalar: it stays a vector operation)
                        _ => false,
                    },
                _ => false,
            };
        }

        private static bool IsInteger(Value value) =>
            value.Type is PrimitiveType && HasScalarType(value);

        /// <summary>
        /// Returns true if the value is a load of 8 or 16 bits: GenerateUniformLoad keeps them in a scalar for the
        /// conversions to a wider integer (the upper bits are zero, whatever the sign of the type).
        /// </summary>
        private static bool IsNarrowIntegerLoad(Value value) =>
            value is Load { BasicValueType: BasicValueType.Int8 or BasicValueType.Int16 };

        /// <summary>
        /// Returns true if something reads the vector of a value that is computed as a scalar.
        /// </summary>
        private bool NeedsVector(Value value)
        {
            // The lanes that leave a loop keep their value in a vector (CaptureLoopExitValues)
            if (masks.TryGetLoop(value.BasicBlock, out var loop) && IsUsedOutside(value, loop))
                return true;
            foreach (var use in value.Uses)
            {
                var user = use.Target;
                bool takesScalar = user switch
                {
                    IfBranch _ => shapes.IsUniformBranch(user.BasicBlock),
                    Load _ => shapes.IsUniform(user),
                    TerminatorValue _ => false,
                    _ => EmitsScalar(user) || IsLine(user),
                };
                if (!takesScalar)
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Loads a uniform integer or pointer as a scalar.
        /// </summary>
        private void LoadScalar(Value value)
        {
            var type = GetScalarType(value.Type).AsNotNull();
            if (value is PrimitiveValue primitive)
            {
                if (type == typeof(int))
                    Emitter.LoadIntegerConstant(primitive.Int32Value);
                else
                    Emitter.EmitConstant(primitive.Int64Value);
            }
            else if (scalarLocals.TryGetValue(value, out var local))
            {
                Emitter.Emit(LocalOperation.Load, local);
            }
            else
            {
                Load(value);
                if (type == typeof(int))
                    Specializer.FirstLane32(Emitter);
                else
                    Specializer.FirstLane64(Emitter);
            }
        }

        /// <summary>
        /// Makes the vector of a uniform value of its scalar on the stack.
        /// </summary>
        private void Broadcast(Value value)
        {
            if (GetScalarType(value.Type) == typeof(long))
            {
                Specializer.ConvertScalarTo64(Emitter, VelocityWarpOperationMode.I);
                return;
            }
            Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
            if (value is CompareValue)
                ConvertToBool();
        }

        /// <summary>
        /// Brings zero and nonzero lanes into the form the specializer has for a bool.
        /// </summary>
        private void ConvertToBool()
        {
            Emitter.EmitConstant(0);
            Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
            Specializer.Compare32(Emitter, CompareKind.NotEqual, VelocityWarpOperationMode.I);
        }

        /// <summary>
        /// Stores the scalar on the stack as the given value.
        /// </summary>
        private void StoreScalar(Value value) =>
            StoreScalar(value, value is CompareValue
                ? typeof(int)
                : GetScalarType(value.Type).AsNotNull());

        private void StoreScalar(Value value, Type type)
        {
            if (!value.Uses.HasAny)
            {
                Emitter.Emit(OpCodes.Pop);
                return;
            }
            var local = DeclareValueLocal(value, type);
            scalarLocals.Add(value, local);
            Emitter.Emit(LocalOperation.Store, local);
            if (NeedsVector(value))
            {
                Emitter.Emit(LocalOperation.Load, local);
                Broadcast(value);
                Store(value);
            }
        }

        /// <summary>
        /// Generates the code of a value that is the same in every lane.
        /// </summary>
        /// <returns>False if the value takes the way of every other one.</returns>
        private bool TryGenerateUniform(Value value)
        {
            if (!shapes.IsUniform(value))
                return false;
            switch (value)
            {
                case PrimitiveValue _:
                    // A constant that is only read as a scalar needs no local
                    return HasScalarType(value) && !NeedsVector(value);
                case PhiValue _:
                    // The edges have assigned the scalar
                    if (EmitsScalar(value) && locals.TryGetValue(value, out var vector))
                    {
                        Emitter.Emit(LocalOperation.Load, scalarLocals[value]);
                        Broadcast(value);
                        Emitter.Emit(LocalOperation.Store, vector);
                    }
                    return true;
                case Load load:
                    GenerateUniformLoad(load);
                    return true;
            }
            if (!EmitsScalar(value))
                return false;
            switch (value)
            {
                case GridIndexValue index:
                    EmitGridIndexScalar(index.Dimension);
                    break;
                case GridDimensionValue dimension:
                    LoadContextField(GetGridDimField(dimension.Dimension));
                    break;
                case GroupDimensionValue dimension:
                    LoadContextField(GetGroupDimField(dimension.Dimension));
                    break;
                case PointerCast cast:
                    LoadScalar(cast.Value);
                    break;
                case AddressSpaceCast cast:
                    LoadScalar(cast.Value);
                    break;
                case PointerAsIntCast cast:
                    LoadScalar(cast.Value);
                    break;
                case AsAligned aligned:
                    LoadScalar(aligned.Source);
                    break;
                case IntAsPointerCast cast:
                    LoadScalar(cast.Value);
                    if (GetScalarType(cast.SourceType) == typeof(int))
                        Emitter.Emit(OpCodes.Conv_U8);
                    break;
                case LoadFieldAddress address:
                    LoadScalar(address.Source);
                    Emitter.EmitConstant(
                        (long)address.StructureType.GetOffset(address.FieldSpan.Access.Index));
                    Emitter.Emit(OpCodes.Add);
                    break;
                case LoadElementAddress address:
                    LoadScalar(address.Source);
                    LoadScalar(address.Offset);
                    if (GetScalarType(address.Offset.Type) == typeof(int))
                        Emitter.Emit(OpCodes.Conv_I8);
                    Emitter.EmitConstant((long)address.Source.Type
                        .As<AddressSpaceType>(address).ElementType.Size);
                    Emitter.Emit(OpCodes.Mul);
                    Emitter.Emit(OpCodes.Add);
                    break;
                case GetField field:
                    LoadRefAndType(field.ObjectValue, out var objectType);
                    Emitter.LoadField(objectType, field.FieldSpan.Index);
                    if (GetScalarType(value.Type) == typeof(int))
                        Specializer.FirstLane32(Emitter);
                    else
                        Specializer.FirstLane64(Emitter);
                    break;
                case ConvertValue convert:
                    if (IsNarrowIntegerLoad(convert.Value))
                    {
                        Emitter.Emit(LocalOperation.Load, scalarLocals[convert.Value]);
                        if (!convert.IsSourceUnsigned)
                        {
                            Emitter.Emit(convert.Value.BasicValueType == BasicValueType.Int8
                                ? OpCodes.Conv_I1
                                : OpCodes.Conv_I2);
                        }
                    }
                    else
                    {
                        LoadScalar(convert.Value);
                    }
                    if (GetScalarType(value.Type) == typeof(int))
                        Emitter.Emit(OpCodes.Conv_I4);
                    else
                        Emitter.Emit(convert.IsSourceUnsigned ? OpCodes.Conv_U8 : OpCodes.Conv_I8);
                    break;
                case UnaryArithmeticValue unary:
                    LoadScalar(unary.Value);
                    Emitter.Emit(
                        unary.Kind == UnaryArithmeticKind.Neg ? OpCodes.Neg : OpCodes.Not);
                    break;
                case BinaryArithmeticValue binary:
                    GenerateScalar(binary);
                    break;
                case CompareValue compare:
                    GenerateScalar(compare);
                    break;
                default:
                    throw new InvalidCodeGenerationException();
            }
            StoreScalar(value);
            return true;
        }

        private void GenerateScalar(BinaryArithmeticValue value)
        {
            bool unsigned = value.GetWarpMode() == VelocityWarpOperationMode.U;
            bool is64Bit = GetScalarType(value.Type) == typeof(long);
            LoadScalar(value.Left);
            LoadScalar(value.Right);
            switch (value.Kind)
            {
                case BinaryArithmeticKind.Add:
                    Emitter.Emit(OpCodes.Add);
                    break;
                case BinaryArithmeticKind.Sub:
                    Emitter.Emit(OpCodes.Sub);
                    break;
                case BinaryArithmeticKind.Mul:
                    Emitter.Emit(OpCodes.Mul);
                    break;
                case BinaryArithmeticKind.And:
                    Emitter.Emit(OpCodes.And);
                    break;
                case BinaryArithmeticKind.Or:
                    Emitter.Emit(OpCodes.Or);
                    break;
                case BinaryArithmeticKind.Xor:
                    Emitter.Emit(OpCodes.Xor);
                    break;
                case BinaryArithmeticKind.Shl:
                case BinaryArithmeticKind.Shr:
                    // The count is taken modulo the width, as in the vector operations
                    if (GetScalarType(value.Right.Type) == typeof(long))
                        Emitter.Emit(OpCodes.Conv_I4);
                    Emitter.EmitConstant(is64Bit ? 63 : 31);
                    Emitter.Emit(OpCodes.And);
                    Emitter.Emit(value.Kind == BinaryArithmeticKind.Shl
                        ? OpCodes.Shl
                        : unsigned ? OpCodes.Shr_Un : OpCodes.Shr);
                    break;
                case BinaryArithmeticKind.Min:
                    Emitter.EmitCall(is64Bit
                        ? unsigned ? MinUInt64 : MinInt64
                        : unsigned ? MinUInt32 : MinInt32);
                    break;
                case BinaryArithmeticKind.Max:
                    Emitter.EmitCall(is64Bit
                        ? unsigned ? MaxUInt64 : MaxInt64
                        : unsigned ? MaxUInt32 : MaxInt32);
                    break;
                default:
                    throw new InvalidCodeGenerationException();
            }
        }

        private void GenerateScalar(CompareValue value)
        {
            bool unsigned = value.GetWarpMode() == VelocityWarpOperationMode.U;
            LoadScalar(value.Left);
            LoadScalar(value.Right);
            switch (value.Kind)
            {
                case CompareKind.Equal:
                case CompareKind.NotEqual:
                    Emitter.Emit(OpCodes.Ceq);
                    break;
                case CompareKind.LessThan:
                case CompareKind.GreaterEqual:
                    Emitter.Emit(unsigned ? OpCodes.Clt_Un : OpCodes.Clt);
                    break;
                case CompareKind.GreaterThan:
                case CompareKind.LessEqual:
                    Emitter.Emit(unsigned ? OpCodes.Cgt_Un : OpCodes.Cgt);
                    break;
                default:
                    throw new InvalidCodeGenerationException();
            }
            if (value.Kind == CompareKind.NotEqual ||
                value.Kind == CompareKind.GreaterEqual ||
                value.Kind == CompareKind.LessEqual)
            {
                Emitter.EmitConstant(0);
                Emitter.Emit(OpCodes.Ceq);
            }
        }

        /// <summary>
        /// One load for all lanes. A block runs without any active lane, too (see VelocityMasks): its address means nothing
        /// then and is not read.
        /// </summary>
        private void GenerateUniformLoad(Load load)
        {
            if (!load.Uses.HasAny)
                return;
            var basicValueType = load.Type is PointerType
                ? BasicValueType.Int64
                : load.BasicValueType;
            var (type, operation) = basicValueType switch
            {
                BasicValueType.Int1 => (typeof(int), OpCodes.Ldind_U1),
                BasicValueType.Int8 => (typeof(int), OpCodes.Ldind_U1),
                BasicValueType.Float8E4M3 => (typeof(int), OpCodes.Ldind_U1),
                BasicValueType.Float8E5M2 => (typeof(int), OpCodes.Ldind_U1),
                BasicValueType.Int16 => (typeof(int), OpCodes.Ldind_U2),
                BasicValueType.Float16 => (typeof(int), OpCodes.Ldind_U2),
                BasicValueType.BFloat16 => (typeof(int), OpCodes.Ldind_U2),
                BasicValueType.Int32 => (typeof(int), OpCodes.Ldind_I4),
                BasicValueType.Int64 => (typeof(long), OpCodes.Ldind_I8),
                BasicValueType.Float32 => (typeof(float), OpCodes.Ldind_R4),
                BasicValueType.Float64 => (typeof(double), OpCodes.Ldind_R8),
                _ => throw new InvalidCodeGenerationException(),
            };
            if (activeBlocks.IsActive(load.BasicBlock))
            {
                LoadScalar(load.Source);
                Emitter.Emit(OpCodes.Conv_U);
                Emitter.Emit(operation);
            }
            else
            {
                if (!loadedLocals.TryGetValue(type, out var loaded))
                    loadedLocals.Add(type, loaded = Emitter.DeclareLocal(type));

                var noLanes = Emitter.DeclareLabel();
                Emitter.Emit(LocalOperation.Load, GetBlockMask(load.BasicBlock));
                Specializer.CheckForAnyActiveLaneMask(Emitter);
                Emitter.Emit(OpCodes.Brfalse, noLanes);
                LoadScalar(load.Source);
                Emitter.Emit(OpCodes.Conv_U);
                Emitter.Emit(operation);
                Emitter.Emit(LocalOperation.Store, loaded);
                Emitter.MarkLabel(noLanes);
                Emitter.Emit(LocalOperation.Load, loaded);
            }

            if (HasScalarType(load))
            {
                StoreScalar(load);
                return;
            }
            if (IsNarrowIntegerLoad(load))
            {
                StoreScalar(load, typeof(int));
                return;
            }
            switch (basicValueType)
            {
                case BasicValueType.Float32:
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.F);
                    break;
                case BasicValueType.Float64:
                    Specializer.ConvertScalarTo64(Emitter, VelocityWarpOperationMode.D);
                    break;
                default:
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
                    if (basicValueType == BasicValueType.Int1)
                        ConvertToBool();
                    else if (basicValueType.IsNarrowFloat())
                        Specializer.DecodeNarrow(Emitter, basicValueType);
                    break;
            }
            Store(load);
        }

        /// <summary>
        /// Assigns a phi all lanes get the same argument for: as a whole if the edge has lanes, so that the lanes that are
        /// not active keep the value of the others.
        /// </summary>
        private void BindUniformPhi(PhiValue phiValue, Value value, bool isIntermediate, Action passMask)
        {
            bool isScalar = scalarLocals.TryGetValue(phiValue, out var phiLocal);
            if (!isScalar)
                phiLocal = locals[phiValue];
            if (isIntermediate)
            {
                var intermediate = Emitter.DeclareLocal(phiLocal.VariableType);
                (isScalar ? intermediateScalars : intermediatePhis).Add(phiValue, intermediate);
                Emitter.Emit(LocalOperation.Load, phiLocal);
                Emitter.Emit(LocalOperation.Store, intermediate);
            }

            var source = currentBlock.AsNotNull();
            bool hasLanes = activeBlocks.IsActive(source) && LeavesAsAWhole(source);
            var noLanes = Emitter.DeclareLabel();
            if (!hasLanes)
            {
                passMask();
                Specializer.CheckForAnyActiveLaneMask(Emitter);
                Emitter.Emit(OpCodes.Brfalse, noLanes);
            }
            if ((isScalar ? intermediateScalars : intermediatePhis).TryGetValue(value, out var old))
                Emitter.Emit(LocalOperation.Load, old);
            else if (isScalar)
                LoadScalar(value);
            else
                Load(value);
            Emitter.Emit(LocalOperation.Store, phiLocal);
            Emitter.MarkLabel(noLanes);
        }

        /// <summary>
        /// All active lanes take the same edge: a branch around the other one, and for each edge the code of an
        /// unconditional branch.
        /// </summary>
        private void GenerateUniformBranch(IfBranch branch)
        {
            var block = branch.BasicBlock;
            var mask = Emitter.DeclareLocal(Specializer.WarpType32);
            Emitter.Emit(LocalOperation.Load, GetBlockMask(block));
            Emitter.Emit(LocalOperation.Store, mask);

            Value condition = branch.Condition;
            if (scalarLocals.TryGetValue(condition, out var scalar))
            {
                Emitter.Emit(LocalOperation.Load, scalar);
            }
            else
            {
                Load(condition);
                Specializer.CheckForAnyActiveLaneMask(Emitter);
            }

            // Without lanes the condition means nothing. A loop is left then: its body may hold a barrier, which the other
            // warps of the group do not come to
            var (first, second) = (branch.TrueTarget, branch.FalseTarget);
            if (masks.TryGetLoop(block, out var loop) &&
                loop.Contains(first) != loop.Contains(second))
            {
                if (loop.Contains(first))
                {
                    (first, second) = (second, first);
                    Emitter.EmitConstant(0);
                    Emitter.Emit(OpCodes.Ceq);
                }
                if (!activeBlocks.IsActive(block))
                {
                    Emitter.Emit(LocalOperation.Load, mask);
                    Specializer.CheckForNoActiveLaneMask(Emitter);
                    Emitter.Emit(OpCodes.Or);
                }
            }

            var firstLabel = Emitter.DeclareLabel();
            var end = Emitter.DeclareLabel();
            Emitter.Emit(OpCodes.Brtrue, firstLabel);
            GenerateEdge(second);
            Emitter.Emit(OpCodes.Br, end);
            Emitter.MarkLabel(firstLabel);
            GenerateEdge(first);
            Emitter.MarkLabel(end);

            void GenerateEdge(BasicBlock target)
            {
                // (the other edge has not run)
                intermediatePhis.Clear();
                intermediateScalars.Clear();
                var branchBuilder = CreateBranchBuilder(block);
                branchBuilder.RecordBranchTarget(
                    target,
                    () => Emitter.Emit(LocalOperation.Load, mask));
                branchBuilder.EmitBranch();
            }
        }
    }
}
