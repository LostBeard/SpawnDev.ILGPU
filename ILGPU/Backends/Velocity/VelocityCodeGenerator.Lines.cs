// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityCodeGenerator.Lines.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.IL;
using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Reflection.Emit;

namespace ILGPU.Backends.Velocity
{
    // Lines: values that are "the first lane's number + the lane's number", such as a thread index plus something all lanes
    // have in common, and the addresses of elements with such an index. The first lane's number is a scalar. A load or store
    // at such an address is one vector access when all lanes are active, without computing or comparing the lanes' addresses
    // (stage 2 of Plans/velocity-uniform-values-2026-12-27.md).
    partial class VelocityCodeGenerator<TILEmitter>
    {
        /// <summary>
        /// Where a line comes from.
        /// </summary>
        /// <param name="InLine">
        /// An int that is 0 if the lanes do not follow each other in this warp: a row of the group ends within it. Null: they
        /// always do.
        /// </param>
        /// <param name="LaneOffsets">
        /// What each lane adds to the number of the first one. Null: the number of the lane.
        /// </param>
        private sealed record LineOrigin(ILLocal? InLine, ILLocal? LaneOffsets);

        private static readonly LineOrigin LaneNumbers = new(null, null);

        private readonly Dictionary<Value, bool> isLine = new();
        private readonly Dictionary<Value, (ILLocal First, LineOrigin Origin)> lines = new();

        /// <summary>
        /// The thread index of an implicitly grouped kernel: a number, or a structure with its coordinates.
        /// </summary>
        private readonly Parameter? indexParameter;
        private readonly bool isLinearIndex;

        /// <summary>
        /// Returns the local with the first lane's number of a linear thread index.
        /// </summary>
        protected virtual ILLocal LinearIndex => throw new InvalidCodeGenerationException();

        /// <summary>
        /// Returns true if the user reads the value in the same iteration of every loop the value is computed in.
        /// </summary>
        private bool IsReadInItsLoop(Value value, Value user) =>
            value is Parameter || value is PrimitiveValue ||
            !masks.TryGetLoop(value.BasicBlock, out var loop) ||
            loop.Contains(user.BasicBlock);

        /// <summary>
        /// Returns true if the value is a line (see above).
        /// </summary>
        private bool IsLine(Value value)
        {
            if (!Specializer.SupportsLines || shapes.IsUniform(value))
                return false;
            if (!isLine.TryGetValue(value, out bool result))
                isLine.Add(value, result = DetermineLine(value));
            return result;
        }

        private bool DetermineLine(Value value)
        {
            bool IsLineOperand(Value operand) =>
                IsLine(operand) && IsReadInItsLoop(operand, value);
            bool IsUniformOperand(Value operand) =>
                shapes.IsUniform(operand) && IsReadInItsLoop(operand, value);

            switch (value)
            {
                case Parameter _:
                    return isLinearIndex && value == indexParameter;
                case GroupIndexValue index:
                    return index.Dimension == DeviceConstantDimension3D.X;
                case GetField field:
                    return !field.FieldSpan.HasSpan && field.FieldSpan.Index == 0 &&
                        indexParameter is not null && !isLinearIndex &&
                        field.ObjectValue.Resolve() == indexParameter;
                case BinaryArithmeticValue binary:
                    if (binary.BasicValueType != BasicValueType.Int32)
                        return false;
                    return binary.Kind switch
                    {
                        BinaryArithmeticKind.Add =>
                            IsLineOperand(binary.Left) && IsUniformOperand(binary.Right) ||
                            IsUniformOperand(binary.Left) && IsLineOperand(binary.Right),
                        BinaryArithmeticKind.Sub =>
                            IsLineOperand(binary.Left) && IsUniformOperand(binary.Right),
                        _ => false,
                    };
                case ConvertValue convert:
                    // Only as the index of an element: there no active lane has a number that wrapped around
                    Value source = convert.Value;
                    if (convert.BasicValueType != BasicValueType.Int64 || convert.IsSourceUnsigned ||
                        source.BasicValueType != BasicValueType.Int32 || !IsLineOperand(source))
                    {
                        return false;
                    }
                    foreach (var use in convert.Uses)
                    {
                        if (!(use.Target is LoadElementAddress element) || !HasLineForm(element) ||
                            !IsReadInItsLoop(convert, element))
                        {
                            return false;
                        }
                    }
                    return true;
                case LoadElementAddress address:
                    return HasLineForm(address) && IsLineOperand(address.Offset);
                case AddressSpaceCast cast:
                    return IsLineOperand(cast.Value);
                default:
                    return false;
            }
        }

        /// <summary>
        /// Returns true if the address is a line whenever its index is one.
        /// </summary>
        private bool HasLineForm(LoadElementAddress address)
        {
            Value source = address.Source;
            return source.Type is PointerType pointer &&
                shapes.IsUniform(source) && IsReadInItsLoop(source, address) &&
                !pointer.ElementType.BasicValueType.IsPackedNibble() &&
                BitOperations.IsPow2(pointer.ElementType.Size);
        }

        /// <summary>
        /// The distance of the lanes' addresses in bytes.
        /// </summary>
        private static int GetLineElementSize(Value address)
        {
            while (address is AddressSpaceCast cast)
                address = cast.Value;
            return ((LoadElementAddress)address).Source.Type
                .As<PointerType>(address).ElementType.Size;
        }

        /// <summary>
        /// Returns true if all lanes together read or write a piece of memory without gaps.
        /// </summary>
        private bool IsLineAccess(Value address, Value access, TypeNode type) =>
            (type is PointerType ||
            type is PrimitiveType primitive && !primitive.BasicValueType.IsPackedNibble()) &&
            IsLine(address) && IsReadInItsLoop(address, access) &&
            GetLineElementSize(address) == type.Size;

        /// <summary>
        /// Returns true if something reads the number of each lane.
        /// </summary>
        private bool NeedsLineVector(Value value)
        {
            if (masks.TryGetLoop(value.BasicBlock, out var loop) && IsUsedOutside(value, loop))
                return true;
            foreach (var use in value.Uses)
            {
                bool takesFirst = use.Target switch
                {
                    Load load => IsLineAccess(value, load, load.Type),
                    Store store => store.Value.Resolve() != value &&
                        IsLineAccess(value, store, store.Value.Type),
                    _ => IsLine(use.Target),
                };
                if (!takesFirst)
                    return true;
            }
            return false;
        }

        private (ILLocal First, LineOrigin Origin) GetLine(Value value) =>
            value is Parameter ? (LinearIndex, LaneNumbers) : lines[value];

        private void LoadFirst(Value value) =>
            Emitter.Emit(LocalOperation.Load, GetLine(value).First);

        private void LoadLaneOffsets(LineOrigin origin)
        {
            if (origin.LaneOffsets is ILLocal offsets)
                Emitter.Emit(LocalOperation.Load, offsets);
            else
                Specializer.LoadLaneIndexVector32(Emitter);
        }

        /// <summary>
        /// Generates the code of a line, or of a load or store at one.
        /// </summary>
        /// <returns>False if the value takes the way of every other one.</returns>
        private bool TryGenerateLine(Value value)
        {
            switch (value)
            {
                case Load load:
                    if (!IsLineAccess(load.Source, load, load.Type))
                        return false;
                    LoadLineAccess(load.BasicBlock, load.Source);
                    Specializer.Load(Emitter, GetAccessType(load.Type), line: true);
                    Store(load);
                    return true;
                case Store store:
                    if (!IsLineAccess(store.Target, store, store.Value.Type))
                        return false;
                    LoadLineAccess(store.BasicBlock, store.Target);
                    Load(store.Value);
                    Specializer.Store(Emitter, GetAccessType(store.Value.Type), line: true);
                    return true;
            }
            if (!IsLine(value))
                return false;

            LineOrigin origin;
            switch (value)
            {
                case GroupIndexValue _:
                    origin = EmitGroupLine();
                    break;
                case GetField _:
                    EmitGridIndexScalar(DeviceConstantDimension3D.X);
                    LoadContextField(GetGroupDimField(DeviceConstantDimension3D.X));
                    Emitter.Emit(OpCodes.Mul);
                    origin = EmitGroupLine();
                    Emitter.Emit(OpCodes.Add);
                    break;
                case BinaryArithmeticValue binary:
                    bool isLeft = IsLine(binary.Left);
                    origin = GetLine(isLeft ? binary.Left : binary.Right).Origin;
                    if (isLeft)
                        LoadFirst(binary.Left);
                    else
                        LoadScalar(binary.Left);
                    if (isLeft)
                        LoadScalar(binary.Right);
                    else
                        LoadFirst(binary.Right);
                    Emitter.Emit(
                        binary.Kind == BinaryArithmeticKind.Add ? OpCodes.Add : OpCodes.Sub);
                    break;
                case ConvertValue convert:
                    origin = GetLine(convert.Value).Origin;
                    LoadFirst(convert.Value);
                    Emitter.Emit(OpCodes.Conv_I8);
                    break;
                case LoadElementAddress address:
                    origin = GetLine(address.Offset).Origin;
                    LoadScalar(address.Source);
                    LoadFirst(address.Offset);
                    Emitter.Emit(OpCodes.Conv_I8);
                    Emitter.EmitConstant((long)GetLineElementSize(address));
                    Emitter.Emit(OpCodes.Mul);
                    Emitter.Emit(OpCodes.Add);
                    break;
                case AddressSpaceCast cast:
                    origin = GetLine(cast.Value).Origin;
                    LoadFirst(cast.Value);
                    break;
                default:
                    throw new InvalidCodeGenerationException();
            }

            bool is32Bit = value.BasicValueType == BasicValueType.Int32;
            var first = DeclareValueLocal(value, is32Bit ? typeof(int) : typeof(long));
            Emitter.Emit(LocalOperation.Store, first);
            lines.Add(value, (first, origin));
            if (value is ConvertValue || !NeedsLineVector(value))
                return true;

            Emitter.Emit(LocalOperation.Load, first);
            if (is32Bit)
            {
                Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
                LoadLaneOffsets(origin);
                Specializer.BinaryOperation32(
                    Emitter,
                    BinaryArithmeticKind.Add,
                    VelocityWarpOperationMode.I);
            }
            else
            {
                Specializer.ConvertScalarTo64(Emitter, VelocityWarpOperationMode.I);
                LoadLaneOffsets(origin);
                Specializer.ElementAddress(
                    Emitter,
                    BitOperations.Log2((uint)GetLineElementSize(value)),
                    is32BitIndex: true);
            }
            Store(value);
            return true;
        }

        private static BasicValueType GetAccessType(TypeNode type) =>
            type is PointerType ? BasicValueType.Int64 : type.BasicValueType;

        /// <summary>
        /// Loads the mask of the block, the first lane's address, whether the lanes follow each other, and what each lane
        /// adds to the index.
        /// </summary>
        private void LoadLineAccess(BasicBlock block, Value address)
        {
            var (first, origin) = GetLine(address);
            Emitter.Emit(LocalOperation.Load, GetBlockMask(block));
            Emitter.Emit(LocalOperation.Load, first);
            if (origin.InLine is ILLocal inLine)
                Emitter.Emit(LocalOperation.Load, inLine);
            else
                Emitter.EmitConstant(1);
            LoadLaneOffsets(origin);
        }

        /// <summary>
        /// Emits the first lane's index in its group in the X dimension. The lanes follow each other if the row of the group
        /// has that many threads left: always, or the warp is not full, in a group of one dimension.
        /// </summary>
        private LineOrigin EmitGroupLine()
        {
            var first = Emitter.DeclareLocal(typeof(int));
            var inLine = Emitter.DeclareLocal(typeof(int));
            var laneOffsets = Emitter.DeclareLocal(Specializer.WarpType32);

            LoadGlobalIndexScalar();
            LoadGroupDimScalar();
            Emitter.Emit(OpCodes.Rem);
            var linear = Emitter.DeclareLabel();
            LoadContextField(IsLinearField);
            Emitter.Emit(OpCodes.Brtrue, linear);
            LoadContextField(GetGroupDimField(DeviceConstantDimension3D.X));
            Emitter.Emit(OpCodes.Rem);
            Emitter.MarkLabel(linear);
            Emitter.Emit(LocalOperation.Store, first);

            // first + lanes <= size of the row
            Emitter.Emit(LocalOperation.Load, first);
            Emitter.EmitConstant(Specializer.WarpSize);
            Emitter.Emit(OpCodes.Add);
            LoadContextField(GetGroupDimField(DeviceConstantDimension3D.X));
            Emitter.Emit(OpCodes.Cgt);
            Emitter.EmitConstant(0);
            Emitter.Emit(OpCodes.Ceq);
            Emitter.Emit(LocalOperation.Store, inLine);

            // In a group of one dimension each lane adds its number
            var hasRows = Emitter.DeclareLabel();
            var done = Emitter.DeclareLabel();
            LoadContextField(IsLinearField);
            Emitter.Emit(OpCodes.Brfalse, hasRows);
            Specializer.LoadLaneIndexVector32(Emitter);
            Emitter.Emit(LocalOperation.Store, laneOffsets);
            Emitter.Emit(OpCodes.Br, done);
            Emitter.MarkLabel(hasRows);
            EmitGroupIndex(DeviceConstantDimension3D.X);
            Emitter.Emit(LocalOperation.Load, first);
            Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
            Specializer.BinaryOperation32(
                Emitter,
                BinaryArithmeticKind.Sub,
                VelocityWarpOperationMode.I);
            Emitter.Emit(LocalOperation.Store, laneOffsets);
            Emitter.MarkLabel(done);

            Emitter.Emit(LocalOperation.Load, first);
            return new LineOrigin(inLine, laneOffsets);
        }
    }
}
