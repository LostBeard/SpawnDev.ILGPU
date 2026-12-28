// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2023-2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityCodeGenerator.Values.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.IL;
using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Runtime.Velocity;
using ILGPU.Util;
using System;
using System.Reflection.Emit;

namespace ILGPU.Backends.Velocity
{
    partial class VelocityCodeGenerator<TILEmitter>
    {
        /// <summary>
        /// Loads the current global index.
        /// </summary>
        protected abstract void LoadGlobalIndexScalar();

        /// <summary>
        /// Loads the current group dimension.
        /// </summary>
        protected abstract void LoadGroupDimScalar();

        /// <summary>
        /// Loads the current grid dimension.
        /// </summary>
        protected abstract void LoadGridDimScalar();

        /// <summary>
        /// Loads the number of threads of the current group that earlier warps covered.
        /// </summary>
        protected virtual void LoadCoveredInGroupScalar()
        {
            LoadGlobalIndexScalar();
            LoadGroupDimScalar();
            Emitter.Emit(OpCodes.Rem);
        }

        /// <inheritdoc/>
        public void GenerateCode(MethodCall methodCall)
        {
            // Load the execution context
            Emitter.Emit(OpCodes.Ldarg_0);

            // Load the global index
            LoadGlobalIndexScalar();

            // Load the group dimension
            LoadGroupDimScalar();

            // Load the grid dimension
            LoadGridDimScalar();

            // Load the current execution mask
            Emitter.Emit(LocalOperation.Load, GetBlockMask(methodCall.BasicBlock));

            // Load all arguments onto the evaluation stack
            foreach (Value arg in methodCall)
                Load(arg);

            // Call the module method
            var method = Module[methodCall.Target];
            Emitter.EmitCall(method);

            if (!methodCall.Target.IsVoid)
                Store(methodCall);
        }

        /// <inheritdoc/>
        public void GenerateCode(Parameter parameter)
        {
            // Parameters have been bound in the beginning and do not need to be
            // processed here
        }

        /// <inheritdoc/>
        public void GenerateCode(PhiValue phiValue)
        {
            // Phi values need to be allocated in the beginning and do not need to be
            // handled here
        }

        /// <inheritdoc/>
        public void GenerateCode(UnaryArithmeticValue value)
        {
            if (value.Kind == UnaryArithmeticKind.Not &&
                value.BasicValueType == BasicValueType.Int1)
            {
                // A bool's NOT is `value == false`, compared in the specializer's own bool form. The bitwise NOT is
                // only right for an all-ones true: the Scalar warps hold true as 1, and ~1 = -2 is still true, so
                // `flag = !flag` of a constant true never flipped (SpawnDev.Codecs WebPLossyEncoderGpu's I16 mode
                // choice on Velocity Scalar2, the first Velocity device `Velocity()` registers).
                Load(value.Value);
                Specializer.ConvertBoolScalar(Emitter, false);
                Specializer.Compare32(Emitter, CompareKind.Equal, VelocityWarpOperationMode.I);
                Store(value);
                return;
            }
            Load(value.Value);

            // Determine the current warp mode and its bitness
            var warpMode = value.GetWarpMode();

            if (value.IsTreatedAs32Bit())
                Specializer.UnaryOperation32(Emitter, value.Kind, warpMode);
            else
                Specializer.UnaryOperation64(Emitter, value.Kind, warpMode);

            RoundNarrowResult(value);
            Store(value);
        }

        /// <summary>
        /// Rounds the result of an operation on the stack to the low precision float
        /// (Half, BFloat16, FP8, FP4) the value is of, which the lanes compute as floats.
        /// </summary>
        private void RoundNarrowResult(Value value)
        {
            if (value.BasicValueType.IsNarrowFloat())
                Specializer.RoundNarrow(Emitter, value.BasicValueType);
        }

        /// <summary>Loads a value of 32 bit lanes as floats.</summary>
        private void LoadFloat32(Value value)
        {
            Load(value);
            Specializer.LoadedAsFloat32(Emitter);
        }

        /// <inheritdoc/>
        public void GenerateCode(BinaryArithmeticValue value)
        {
            if (value.IsTreatedAs32Bit() &&
                value.GetWarpMode() == VelocityWarpOperationMode.F &&
                Specializer.HasDirectFloat32(value.Kind))
            {
                LoadFloat32(value.Left);
                LoadFloat32(value.Right);
                Specializer.DirectFloat32(Emitter, value.Kind);
                RoundNarrowResult(value);
                Store(value);
                return;
            }

            Load(value.Left);
            if (value.IsTreatedAs32Bit() &&
                value.Kind is BinaryArithmeticKind.Shl or BinaryArithmeticKind.Shr &&
                value.Right.Resolve() is PrimitiveValue count &&
                Specializer.TryShiftByConstant32(
                    Emitter,
                    value.Kind,
                    value.GetWarpMode(),
                    count.Int32Value & 31))
            {
                Store(value);
                return;
            }
            Load(value.Right);

            // Check for operation types
            switch (value.Kind)
            {
                case BinaryArithmeticKind.Shl:
                case BinaryArithmeticKind.Shr:
                    // We need to convert the rhs operations to int64
                    if (!value.IsTreatedAs32Bit())
                        Specializer.Convert32To64(Emitter, VelocityWarpOperationMode.I);
                    break;
            }

            // Determine the current warp mode and its bitness
            var warpMode = value.GetWarpMode();
            if (value.IsTreatedAs32Bit())
                Specializer.BinaryOperation32(Emitter, value.Kind, warpMode);
            else
                Specializer.BinaryOperation64(Emitter, value.Kind, warpMode);
            RoundNarrowResult(value);
            Store(value);
        }

        /// <inheritdoc/>
        public void GenerateCode(TernaryArithmeticValue value)
        {
            if (value.IsTreatedAs32Bit() &&
                value.GetWarpMode() == VelocityWarpOperationMode.F &&
                Specializer.HasDirectFloat32(value.Kind))
            {
                LoadFloat32(value.First);
                LoadFloat32(value.Second);
                LoadFloat32(value.Third);
                Specializer.DirectFloat32(Emitter, value.Kind);
                RoundNarrowResult(value);
                Store(value);
                return;
            }

            Load(value.First);
            Load(value.Second);
            Load(value.Third);

            // Determine the current warp mode and its bitness
            var warpMode = value.GetWarpMode();
            if (value.IsTreatedAs32Bit())
                Specializer.TernaryOperation32(Emitter, value.Kind, warpMode);
            else
                Specializer.TernaryOperation64(Emitter, value.Kind, warpMode);
            RoundNarrowResult(value);
            Store(value);
        }

        /// <inheritdoc/>
        public void GenerateCode(CompareValue value)
        {
            // Determine the current warp mode and its bitness
            var warpMode = value.GetWarpMode();
            bool is32Bit = value.CompareType.GetBasicValueType().IsTreatedAs32Bit();

            // An unordered float comparison (the negation of an ordered one, which is
            // what an inverted branch condition is) is also true when either operand is
            // NaN: `if (x < y)` was taken for NaN once the condition was inverted. So it
            // is the opposite comparison, negated
            bool isUnordered = value.IsUnsignedOrUnordered &&
                warpMode == VelocityWarpOperationMode.F;
            CompareKind? opposite = !isUnordered ? null : value.Kind switch
            {
                CompareKind.LessThan => CompareKind.GreaterEqual,
                CompareKind.LessEqual => CompareKind.GreaterThan,
                CompareKind.GreaterThan => CompareKind.LessEqual,
                CompareKind.GreaterEqual => CompareKind.LessThan,
                _ => null,
            };
            var kind = opposite ?? value.Kind;
            bool direct = warpMode == VelocityWarpOperationMode.F && is32Bit &&
                Specializer.HasDirectFloat32(kind);
            if (direct)
            {
                LoadFloat32(value.Left);
                LoadFloat32(value.Right);
            }
            else
            {
                Load(value.Left);
                Load(value.Right);
            }

            if (direct)
                Specializer.DirectFloat32(Emitter, kind);
            else if (is32Bit)
                Specializer.Compare32(Emitter, kind, warpMode);
            else
                Specializer.Compare64(Emitter, kind, warpMode);

            if (opposite.HasValue)
            {
                Specializer.NegateMask32(Emitter);
            }
            else if (isUnordered && kind == CompareKind.Equal)
            {
                foreach (var operand in new[] { value.Left, value.Right })
                {
                    Load(operand);
                    if (is32Bit)
                    {
                        Specializer.UnaryOperation32(
                            Emitter,
                            UnaryArithmeticKind.IsNaNF,
                            warpMode);
                    }
                    else
                    {
                        Specializer.UnaryOperation64(
                            Emitter,
                            UnaryArithmeticKind.IsNaNF,
                            warpMode);
                    }
                    Specializer.UnifyMask32(Emitter);
                }
            }
            Store(value);
        }

        /// <inheritdoc/>
        public void GenerateCode(ConvertValue value)
        {
            // The low precision types live in the lanes of the type they are computed
            // with: floats for Half, BFloat16, FP8 and FP4, integers for the nibbles.
            // They are converted like their lane type and the result is rounded to the
            // narrow type afterwards
            var sourceType = value.SourceType.GetLaneType();
            var targetType = value.TargetType.GetLaneType();

            // Check to which value we have to convert the current value
            var sourceMode = sourceType.GetWarpMode();
            var targetMode = targetType.GetWarpMode();

            // Load source
            Load(value.Value);

            // A double into a low precision float: round to odd at float precision first, so the demotion to the float
            // lanes is exact and the rounding to the narrow type below is the only one (as from a double on the host)
            if (value.SourceType == ArithmeticBasicValueType.Float64 && value.TargetType.IsNarrowFloat())
                Specializer.RoundToOddAtFloatPrecision64(Emitter);

            // A packed signed nibble is extended first
            if (value.SourceType == ArithmeticBasicValueType.QInt4)
                Specializer.SignExtendNibble(Emitter);

            // Check whether have to expand or to narrow the current values on the stack
            var sourceBasicValueType = sourceType.GetBasicValueType();
            bool sourceIs32Bit = sourceBasicValueType.IsTreatedAs32Bit();
            bool targetIs32Bit = targetType.GetBasicValueType().IsTreatedAs32Bit();

            if (sourceIs32Bit)
            {
                // The source value lives in the 32bit warp world

                // Check whether we have to widen first
                if (targetIs32Bit)
                {
                    // Use the local conversion functionality
                    Specializer.ConvertSoftware32(
                        Emitter,
                        sourceType,
                        targetType);
                }
                else
                {
                    // Use the local conversion mechanism in 32bit mode
                    ArithmeticBasicValueType targetType32;
                    if (sourceBasicValueType.IsFloat())
                    {
                        // Ensure 32bit float compatibility
                        targetType32 = ArithmeticBasicValueType.Float32;
                    }
                    else
                    {
                        // Extent types to 32bit only while preserving the sign
                        targetType32 = targetType.ForceTo32Bit();
                        if (targetType32.IsFloat())
                        {
                            targetType32 = value.IsSourceUnsigned
                                ? ArithmeticBasicValueType.UInt32
                                : ArithmeticBasicValueType.Int32;
                        }
                    }

                    Specializer.ConvertSoftware32(
                        Emitter,
                        sourceType,
                        targetType32);

                    // Widen first
                    Specializer.Convert32To64(Emitter, sourceMode);

                    // Ensure valid data types in 64bit world
                    Specializer.Convert64(Emitter, sourceMode, targetMode);
                }
            }
            else
            {
                // The source value lives in the 64bit warp world

                // Convert the values according to the 64bit type information
                Specializer.Convert64(Emitter, sourceMode, targetMode);

                // We have to enter the 32bit world
                if (targetIs32Bit)
                {
                    // Narrow to 32bit world
                    Specializer.Convert64To32(Emitter, targetMode);

                    // Convert the remaining parts
                    Specializer.ConvertSoftware32(
                        Emitter,
                        targetType.ForceTo32Bit(),
                        targetType);
                }
            }

            // Round to the narrow type
            if (value.TargetType.IsNarrowFloat())
            {
                Specializer.RoundNarrow(
                    Emitter,
                    value.TargetType.GetBasicValueType());
            }
            else if (value.TargetType.IsNibbleInt())
            {
                Specializer.MaskNibble(Emitter);
            }

            Store(value);
        }

        /// <inheritdoc/>
        public void GenerateCode(FloatAsIntCast value)
        {
            var sourceType = value.Value.BasicValueType;
            if (sourceType.IsNarrowFloat())
            {
                // The lanes are floats: the integer is the bits of the narrow type
                Load(value.Value);
                Specializer.EncodeNarrow(Emitter, sourceType);
                Store(value);
                return;
            }

            // Do nothing as this does not change any register contents
            var valueLocal = GetLocal(value.Value);
            Alias(value, valueLocal);
        }

        /// <inheritdoc/>
        public void GenerateCode(IntAsFloatCast value)
        {
            if (value.BasicValueType.IsNarrowFloat())
            {
                // The lanes are floats: decode the bits of the narrow type
                Load(value.Value);
                Specializer.DecodeNarrow(Emitter, value.BasicValueType);
                Store(value);
                return;
            }

            // Do nothing as this does not change any register contents
            var valueLocal = GetLocal(value.Value);
            Alias(value, valueLocal);
        }

        /// <summary>
        /// Emits a new merge operation working on arbitrary values.
        /// </summary>
        protected ILLocal? EmitMerge(
            Value value,
            Func<Type> loadLeft,
            Func<Type> loadRight,
            Action loadCondition,
            Func<Type, ILLocal> getTempLocal)
        {
            // Merges values based on predicate masks
            void MergeLocal(BasicValueType basicValueType)
            {
                if (basicValueType.IsTreatedAs32Bit())
                {
                    // Merge 32bit values
                    Specializer.ConditionalSelect32(Emitter);
                }
                else
                {
                    // Merge 64bit values
                    Specializer.ConditionalSelect64(Emitter);
                }
            }

            // Merge the actual values from all lanes
            if (value.Type is StructureType structureType)
            {
                var targetType = TypeGenerator.GetVectorizedType(structureType);
                var target = getTempLocal(targetType);

                // Iterate over all field elements
                foreach (var (fieldType, fieldAccess) in structureType)
                {
                    // Load arguments
                    Emitter.Emit(LocalOperation.LoadAddress, target);

                    loadCondition();
                    var leftType = loadLeft();
                    Emitter.LoadField(leftType, fieldAccess.Index);
                    var rightType = loadRight();
                    Emitter.LoadField(rightType, fieldAccess.Index);

                    // Merge
                    MergeLocal(fieldType.BasicValueType);

                    // Store field
                    Emitter.StoreField(targetType, fieldAccess.Index);
                }

                return target;
            }
            else
            {
                // A direct merge is possible
                loadCondition();
                loadLeft();
                loadRight();
                MergeLocal(value.BasicValueType);
                return null;
            }
        }

        /// <inheritdoc/>
        public void GenerateCode(Predicate predicate)
        {
            // Load true and false values in reverse order to match API spec
            var falseLocal = GetLocal(predicate.FalseValue);
            var trueLocal = GetLocal(predicate.TrueValue);

            // Emit the merge
            var local = EmitMerge(predicate,
                () =>
                {
                    Emitter.Emit(LocalOperation.Load, falseLocal);
                    return falseLocal.VariableType;
                },
                () =>
                {
                    Emitter.Emit(LocalOperation.Load, trueLocal);
                    return trueLocal.VariableType;
                },
                () => Load(predicate.Condition),
                type => Emitter.DeclareLocal(type));

            // Bind value result
            if (local.HasValue)
                Alias(predicate, local.Value);
            else
                Store(predicate);
        }

        /// <inheritdoc/>
        public void GenerateCode(Alloca alloca)
        {
            // All allocations have already been processed in the beginning.
        }

        /// <inheritdoc/>
        public void GenerateCode(MemoryBarrier barrier) =>
            VelocityTargetSpecializer.MemoryBarrier(Emitter);

        /// <inheritdoc/>
        public void GenerateCode(PrimitiveValue value)
        {
            switch (value.BasicValueType)
            {
                case BasicValueType.Int1:
                    Specializer.ConvertBoolScalar(Emitter, value.Int1Value);
                    break;
                case BasicValueType.Int8:
                    Emitter.LoadIntegerConstant((int)(uint)value.Int8Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.U);
                    break;
                case BasicValueType.Int16:
                    Emitter.LoadIntegerConstant((int)(uint)value.Int16Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.U);
                    break;
                case BasicValueType.Int32:
                    Emitter.LoadIntegerConstant(value.Int32Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.U);
                    break;
                case BasicValueType.Int64:
                    Emitter.EmitConstant(value.Int64Value);
                    Specializer.ConvertScalarTo64(Emitter, VelocityWarpOperationMode.U);
                    break;
                case BasicValueType.Float16:
                    Emitter.EmitConstant((float)value.Float16Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.F);
                    break;
                case BasicValueType.BFloat16:
                    Emitter.EmitConstant((float)value.BFloat16Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.F);
                    break;
                case BasicValueType.Float8E4M3:
                    Emitter.EmitConstant((float)value.Float8E4M3Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.F);
                    break;
                case BasicValueType.Float8E5M2:
                    Emitter.EmitConstant((float)value.Float8E5M2Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.F);
                    break;
                case BasicValueType.Float4E2M1:
                    Emitter.EmitConstant((float)value.Float4E2M1Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.F);
                    break;
                case BasicValueType.QInt4:
                    // The raw nibble
                    Emitter.LoadIntegerConstant((int)value.QUInt4Value.RawValue & 0xF);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.U);
                    break;
                case BasicValueType.Float32:
                    Emitter.EmitConstant(value.Float32Value);
                    Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.F);
                    break;
                case BasicValueType.Float64:
                    Emitter.EmitConstant(value.Float64Value);
                    Specializer.ConvertScalarTo64(Emitter, VelocityWarpOperationMode.D);
                    break;
                default:
                    throw new NotSupportedIntrinsicException(
                        value.BasicValueType.ToString());
            }
            Store(value);
        }

        /// <inheritdoc/>
        public void GenerateCode(StringValue value)
        {
            Emitter.EmitConstant(value.String);
            Store(value);
        }

        /// <inheritdoc/>
        public void GenerateCode(NullValue value)
        {
            // Check whether we have already loaded a null value
            if (!nullLocals.TryGetValue(value.Type, out var local))
            {
                // If not... load the value
                var tempLocal = Emitter.DeclareLocal(
                    GetVectorizedType(value.Type));
                Emitter.LoadNull(tempLocal);
                nullLocals.Add(value.Type, tempLocal);
                // The FIRST null value of a type was aliased to the empty `local` (TryGetValue's default) instead of
                // the local just declared: a phi merging it crashed the compile (NullReferenceException in
                // GetFieldInfo; SpawnDev.Codecs Vp9KeyframeDecodeStepKernel, a struct defaulted on one path).
                local = tempLocal;
            }
            Alias(value, local);
        }

        /// <inheritdoc/>
        public void GenerateCode(StructureValue value)
        {
            // Generate a local variable that contains the type
            var managedType = GetVectorizedType(value.Type);
            var local = Emitter.DeclareLocal(managedType);

            // Insert all fields
            for (int i = 0, e = value.Count; i < e; ++i)
            {
                Emitter.Emit(LocalOperation.LoadAddress, local);
                Load(value[i]);
                Emitter.StoreField(managedType, i);
            }

            Alias(value, local);
        }

        /// <inheritdoc/>
        public void GenerateCode(GetField value)
        {
            // Check the result type of the operation
            if (!value.FieldSpan.HasSpan)
            {
                // Extract the primitive value from the structure
                LoadRefAndType(value.ObjectValue, out var objectType);
                Emitter.LoadField(objectType, value.FieldSpan.Index);

                // Store field value
                Store(value);
            }
            else
            {
                // The result is a new structure value
                var newObjectType = GetVectorizedType(value.Type);
                var local = Emitter.DeclareLocal(newObjectType);
                // Extract all fields from the structure
                int span = value.FieldSpan.Span;
                for (int i = 0; i < span; ++i)
                {
                    Emitter.Emit(LocalOperation.LoadAddress, local);

                    LoadRefAndType(value.ObjectValue, out var objectType);
                    Emitter.LoadField(
                        objectType,
                        i + value.FieldSpan.Index);

                    Emitter.StoreField(newObjectType, i);
                }

                // Bind the current value
                Alias(value, local);
            }
        }

        /// <inheritdoc/>
        public void GenerateCode(SetField value)
        {
            var mask = GetBlockMask(value.BasicBlock);

            // The result operation will be another structure instance
            LoadVectorized(value.ObjectValue, out var type);

            // Copy object instance
            var local = Emitter.DeclareLocal(type);
            Emitter.Emit(LocalOperation.Store, local);

            var structureType = value.ObjectValue.Type.As<StructureType>(value);
            for (int i = 0, e = value.FieldSpan.Span; i < e; ++i)
            {
                // Load the base address
                int fieldOffset = value.FieldSpan.Index + i;
                Emitter.Emit(LocalOperation.LoadAddress, local);

                // Load the mask
                Emitter.Emit(LocalOperation.Load, mask);

                // Load the source value
                Emitter.Emit(LocalOperation.LoadAddress, local);
                Emitter.LoadField(type, fieldOffset);

                // Load the target value to store
                if (e > 1)
                {
                    LoadRefAndType(value.Value, out var valueType);
                    Emitter.LoadField(valueType, i);
                }
                else
                {
                    // Load the whole value
                    Load(value.Value);
                }

                // Merge data
                if (structureType[fieldOffset].BasicValueType.IsTreatedAs32Bit())
                    Specializer.ConditionalSelect32(Emitter);
                else
                    Specializer.ConditionalSelect64(Emitter);

                // Store merged value
                Emitter.StoreField(type, fieldOffset);
            }

            Alias(value, local);
        }

        /// <inheritdoc/>
        public void GenerateCode(DebugAssertOperation debug)
        {
            // If the mask is active emit a failed debug assertion
            var blockMask = GetBlockMask(debug.BasicBlock);
            Emitter.Emit(LocalOperation.Load, blockMask);

            // Load the debug condition
            Load(debug.Condition);

            // Load the debug error message
            string errorMessage = debug.Message.Resolve() is StringValue stringValue
                ? debug.Location.FormatErrorMessage(stringValue.String)
                : "Assertion failed";
            Emitter.EmitConstant(errorMessage);

            var locationInfo = debug.GetLocationInfo();
            Emitter.EmitConstant(locationInfo.FileName);
            Emitter.EmitConstant(locationInfo.Line);
            Emitter.EmitConstant(locationInfo.Method);

            // Call our assertion method
            Specializer.DebugAssertFailed(Emitter);
        }

        /// <inheritdoc/>
        public void GenerateCode(WriteToOutput output) =>
            throw new NotSupportedIntrinsicException();
    }
}
