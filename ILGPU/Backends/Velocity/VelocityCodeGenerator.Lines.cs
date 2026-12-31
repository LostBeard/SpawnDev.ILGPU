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
    //
    // Flat values: a kernel that computes "row = i / n, column = i % n" has the same row in all lanes and columns that follow
    // each other, unless a row ends within the warp. The quotient and the remainder are computed as vectors, once, and compared:
    // that gives the flag of an origin. Sums, differences and products of them with uniform values, such as row * n + k, have
    // the first lane's number as a scalar, and what each lane adds as a vector that does not change in a loop over k. A load at
    // a flat address is one scalar load if the flag is set. If it is not, each lane reads at its own place.
    //
    // The Y and Z coordinates of a thread's index are flat, too, when the group has one dimension: the launch says so, and
    // nothing has to be compared. So an element of a plane at y * width + x is on a line.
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
        /// <remarks>
        /// For a flat value the flag says that all lanes have the number of the first one.
        /// </remarks>
        private sealed record LineOrigin(ILLocal? InLine, ILLocal? LaneOffsets);

        private static readonly LineOrigin LaneNumbers = new(null, null);

        private readonly Dictionary<Value, bool> isLine = new();
        private readonly Dictionary<Value, bool> isFlat = new();
        private readonly Dictionary<Value, bool> leadsToLoad = new();
        private readonly Dictionary<Value, bool> hasQuotient = new();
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
        /// Returns true if the value is a coordinate of the thread index of an implicitly grouped kernel.
        /// </summary>
        private bool IsCoordinate(GetField field) =>
            !field.FieldSpan.HasSpan && indexParameter is not null && !isLinearIndex &&
            field.ObjectValue.Resolve() == indexParameter;

        /// <summary>
        /// Answers a question about a value whose answer depends on the answers for its neighbors: those are found first. A
        /// kernel can be a chain of thousands of operations, for which there is no room on the stack with nested calls.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <param name="known">The answers so far.</param>
        /// <param name="addNeighbors">Adds the values whose answers are needed.</param>
        /// <param name="determine">Gives the answer when those of the neighbors are known.</param>
        private static bool Determine(
            Value value,
            Dictionary<Value, bool> known,
            Action<Value, Stack<(Value, bool)>> addNeighbors,
            Func<Value, bool> determine)
        {
            if (known.TryGetValue(value, out bool result))
                return result;
            var pending = new Stack<(Value Value, bool IsReady)>();
            pending.Push((value, false));
            while (pending.TryPop(out var next))
            {
                if (next.IsReady)
                {
                    known[next.Value] = determine(next.Value);
                }
                else if (known.TryAdd(next.Value, false))
                {
                    pending.Push((next.Value, true));
                    addNeighbors(next.Value, pending);
                }
            }
            return known[value];
        }

        /// <summary>
        /// Adds the operands of an index or an address that are not the same in all lanes.
        /// </summary>
        private void AddOperands(Value value, Stack<(Value, bool)> pending)
        {
            void Add(Value operand)
            {
                if (!shapes.IsUniform(operand))
                    pending.Push((operand, false));
            }

            switch (value)
            {
                case BinaryArithmeticValue binary:
                    Add(binary.Left);
                    Add(binary.Right);
                    break;
                case ConvertValue convert:
                    Add(convert.Value);
                    break;
                case LoadElementAddress address:
                    Add(address.Offset);
                    break;
                case AddressSpaceCast cast:
                    Add(cast.Value);
                    break;
            }
        }

        /// <summary>
        /// Returns true if the lanes of a line have the same number and do not follow each other.
        /// </summary>
        private bool IsFlat(Value value) =>
            Determine(value, isFlat, AddOperands, DetermineFlat);

        private bool DetermineFlat(Value value) =>
            value switch
            {
                BinaryArithmeticValue binary => binary.Kind switch
                {
                    BinaryArithmeticKind.Rem => IsFlat(binary.Left),
                    BinaryArithmeticKind.Add =>
                        IsFlatOrUniform(binary.Left) && IsFlatOrUniform(binary.Right),
                    BinaryArithmeticKind.Sub =>
                        IsFlatOrUniform(binary.Left) == IsFlatOrUniform(binary.Right),
                    _ => true,
                },
                ConvertValue convert => IsFlat(convert.Value),
                LoadElementAddress address => IsFlat(address.Offset),
                AddressSpaceCast cast => IsFlat(cast.Value),
                GetField field => IsCoordinate(field) && field.FieldSpan.Index > 0,
                _ => false,
            };

        private bool IsFlatOrUniform(Value value) => shapes.IsUniform(value) || IsFlat(value);

        /// <summary>
        /// Returns true if something is loaded from a place that is computed from the value: only then it is worth the test
        /// whether the lanes have the same number or follow each other. Where nothing has to be tested, a store is enough.
        /// </summary>
        private bool LeadsToLoad(Value value) =>
            Determine(value, leadsToLoad, AddUsers, DetermineLeadsToLoad);

        private static void AddUsers(Value value, Stack<(Value, bool)> pending)
        {
            foreach (var use in value.Uses)
            {
                if (use.Target is BinaryArithmeticValue or ConvertValue or LoadElementAddress or AddressSpaceCast)
                    pending.Push((use.Target, false));
            }
        }

        private bool DetermineLeadsToLoad(Value value)
        {
            foreach (var use in value.Uses)
            {
                bool result = use.Target switch
                {
                    Load _ => value is LoadElementAddress || value is AddressSpaceCast,
                    Store store => store.Target.Resolve() == value && !HasQuotient(value),
                    BinaryArithmeticValue binary => binary.BasicValueType == BasicValueType.Int32 &&
                        binary.Kind is BinaryArithmeticKind.Add or BinaryArithmeticKind.Sub or
                            BinaryArithmeticKind.Mul or BinaryArithmeticKind.Shl or
                            BinaryArithmeticKind.Div or BinaryArithmeticKind.Rem &&
                        LeadsToLoad(binary),
                    ConvertValue convert => LeadsToLoad(convert),
                    LoadElementAddress address => address.Offset.Resolve() == value && LeadsToLoad(address),
                    AddressSpaceCast cast => LeadsToLoad(cast),
                    _ => false,
                };
                if (result)
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Returns true if an address or an index is computed with a quotient or a remainder, whose lanes have to be compared.
        /// </summary>
        private bool HasQuotient(Value value) =>
            !shapes.IsUniform(value) &&
            Determine(value, hasQuotient, AddOperands, DetermineQuotient);

        private bool DetermineQuotient(Value value) =>
            value switch
            {
                BinaryArithmeticValue binary => IsQuotientOrRemainder(binary) ||
                    HasQuotient(binary.Left) || HasQuotient(binary.Right),
                ConvertValue convert => HasQuotient(convert.Value),
                LoadElementAddress address => HasQuotient(address.Offset),
                AddressSpaceCast cast => HasQuotient(cast.Value),
                _ => false,
            };

        private static bool IsQuotientOrRemainder(Value value) =>
            value is BinaryArithmeticValue
            {
                Kind: BinaryArithmeticKind.Div or BinaryArithmeticKind.Rem
            };

        /// <summary>
        /// Returns true if the value is a line (see above).
        /// </summary>
        private bool IsLine(Value value) =>
            Specializer.SupportsLines && !shapes.IsUniform(value) &&
            Determine(value, isLine, AddOperands, DetermineLine);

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
                    return IsCoordinate(field) &&
                        (field.FieldSpan.Index == 0 || LeadsToLoad(field));
                case BinaryArithmeticValue binary:
                    if (binary.BasicValueType != BasicValueType.Int32)
                        return false;
                    bool isLeftLine = IsLineOperand(binary.Left);
                    bool isRightLine = IsLineOperand(binary.Right);
                    return binary.Kind switch
                    {
                        BinaryArithmeticKind.Add =>
                            isLeftLine && IsUniformOperand(binary.Right) ||
                            IsUniformOperand(binary.Left) && isRightLine ||
                            isLeftLine && isRightLine && LeadsToLoad(binary) &&
                                (IsFlat(binary.Left) || IsFlat(binary.Right)),
                        BinaryArithmeticKind.Sub =>
                            isLeftLine && IsUniformOperand(binary.Right) ||
                            isRightLine && LeadsToLoad(binary) && (isLeftLine
                                ? IsFlat(binary.Right) || !IsFlat(binary.Left)
                                : IsUniformOperand(binary.Left) && IsFlat(binary.Right)),
                        BinaryArithmeticKind.Mul => LeadsToLoad(binary) &&
                            (isLeftLine && IsFlat(binary.Left) && IsUniformOperand(binary.Right) ||
                            isRightLine && IsFlat(binary.Right) && IsUniformOperand(binary.Left)),
                        BinaryArithmeticKind.Shl => LeadsToLoad(binary) &&
                            isLeftLine && IsFlat(binary.Left) && IsUniformOperand(binary.Right) &&
                            IsInteger(binary.Right),
                        BinaryArithmeticKind.Div or BinaryArithmeticKind.Rem =>
                            LeadsToLoad(binary) && isLeftLine && IsUniformOperand(binary.Right),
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
            IsAccess(address, access, type) && !IsFlat(address);

        /// <summary>
        /// Returns true if all lanes read the same place.
        /// </summary>
        private bool IsFlatAccess(Value address, Value access, TypeNode type) =>
            IsAccess(address, access, type) && IsFlat(address);

        private bool IsAccess(Value address, Value access, TypeNode type) =>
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
                    Load load => IsAccess(value, load, load.Type),
                    Store store => store.Value.Resolve() != value &&
                        IsLineAccess(value, store, store.Value.Type),
                    _ => IsLine(use.Target) && !IsQuotientOrRemainder(use.Target),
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
                    if (IsFlatAccess(load.Source, load, load.Type))
                    {
                        LoadLineAccess(load.BasicBlock, load.Source);
                        Emitter.EmitConstant(activeBlocks.IsActive(load.BasicBlock) ? 1 : 0);
                        Specializer.Load(Emitter, GetAccessType(load.Type), flat: true);
                        Store(load);
                        return true;
                    }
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
            if (IsQuotientOrRemainder(value))
            {
                GenerateQuotientOrRemainder(value);
                return true;
            }

            LineOrigin origin;
            switch (value)
            {
                case GroupIndexValue _:
                    origin = EmitGroupLine();
                    break;
                case GetField field when field.FieldSpan.Index > 0:
                    origin = EmitFlatCoordinate((DeviceConstantDimension3D)field.FieldSpan.Index);
                    break;
                case GetField _:
                    EmitGridIndexScalar(DeviceConstantDimension3D.X);
                    LoadContextField(GetGroupDimField(DeviceConstantDimension3D.X));
                    Emitter.Emit(OpCodes.Mul);
                    origin = EmitGroupLine();
                    Emitter.Emit(OpCodes.Add);
                    break;
                case BinaryArithmeticValue binary when
                    IsLine(binary.Left) && IsLine(binary.Right) ||
                    binary.Kind is BinaryArithmeticKind.Mul or BinaryArithmeticKind.Shl ||
                    binary.Kind == BinaryArithmeticKind.Sub && IsLine(binary.Right):
                    origin = EmitCombinedLine(binary);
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
                    EmitElementAddress(address, GetLineElementSize(address));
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

        /// <summary>
        /// Generates a quotient or a remainder as a vector, and finds out whether its lanes have the same number, or numbers
        /// that follow each other.
        /// </summary>
        private void GenerateQuotientOrRemainder(Value value)
        {
            this.GenerateCodeFor(value);

            var first = DeclareValueLocal(value, typeof(int));
            Load(value);
            Specializer.FirstLane32(Emitter);
            Emitter.Emit(LocalOperation.Store, first);

            var laneOffsets = Emitter.DeclareLocal(Specializer.WarpType32);
            Load(value);
            Emitter.Emit(LocalOperation.Load, first);
            Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
            Specializer.BinaryOperation32(
                Emitter,
                BinaryArithmeticKind.Sub,
                VelocityWarpOperationMode.I);
            Emitter.Emit(LocalOperation.Store, laneOffsets);

            var inLine = Emitter.DeclareLocal(typeof(int));
            Emitter.Emit(LocalOperation.Load, laneOffsets);
            Specializer.TestLaneOffsets(Emitter, IsFlat(value));
            Emitter.Emit(LocalOperation.Store, inLine);
            lines.Add(value, (first, new LineOrigin(inLine, laneOffsets)));
        }

        /// <summary>
        /// Emits the first lane's number of a sum or difference of two lines, or of a flat value and a uniform one, and what
        /// each lane adds to it.
        /// </summary>
        private LineOrigin EmitCombinedLine(BinaryArithmeticValue value)
        {
            LineOrigin? left = IsLine(value.Left) ? GetLine(value.Left).Origin : null;
            LineOrigin? right = IsLine(value.Right) ? GetLine(value.Right).Origin : null;
            bool isProduct = value.Kind is BinaryArithmeticKind.Mul or BinaryArithmeticKind.Shl;

            // What the lanes add: in a sum a uniform value has nothing, in a product it is the factor
            void LoadOffsets(Value operand, LineOrigin? origin)
            {
                if (origin is not null)
                {
                    LoadLaneOffsets(origin);
                    return;
                }
                if (!isProduct)
                {
                    Emitter.EmitConstant(0);
                }
                else
                {
                    LoadScalar(operand);
                    if (GetScalarType(operand.Type) == typeof(long))
                        Emitter.Emit(OpCodes.Conv_I4);
                }
                Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
            }
            LoadOffsets(value.Left, left);
            LoadOffsets(value.Right, right);
            Specializer.BinaryOperation32(Emitter, value.Kind, VelocityWarpOperationMode.I);
            var laneOffsets = Emitter.DeclareLocal(Specializer.WarpType32);
            Emitter.Emit(LocalOperation.Store, laneOffsets);

            var inLine = left?.InLine ?? right?.InLine;
            if (left?.InLine is ILLocal leftInLine && right?.InLine is ILLocal rightInLine &&
                leftInLine.Index != rightInLine.Index)
            {
                inLine = Emitter.DeclareLocal(typeof(int));
                Emitter.Emit(LocalOperation.Load, leftInLine);
                Emitter.Emit(LocalOperation.Load, rightInLine);
                Emitter.Emit(OpCodes.And);
                Emitter.Emit(LocalOperation.Store, inLine.Value);
            }

            void LoadNumber(Value operand, LineOrigin? origin)
            {
                if (origin is null)
                    LoadScalar(operand);
                else
                    LoadFirst(operand);
            }
            LoadNumber(value.Left, left);
            LoadNumber(value.Right, right);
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
                default:
                    if (GetScalarType(value.Right.Type) == typeof(long))
                        Emitter.Emit(OpCodes.Conv_I4);
                    Emitter.EmitConstant(31);
                    Emitter.Emit(OpCodes.And);
                    Emitter.Emit(OpCodes.Shl);
                    break;
            }
            return new LineOrigin(inLine, laneOffsets);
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
        /// Emits the first lane's coordinate in the Y or Z dimension. All lanes have it in common in a group of one dimension.
        /// </summary>
        private LineOrigin EmitFlatCoordinate(DeviceConstantDimension3D dimension)
        {
            var first = Emitter.DeclareLocal(typeof(int));
            var isFlat = Emitter.DeclareLocal(typeof(int));
            var laneOffsets = Emitter.DeclareLocal(Specializer.WarpType32);

            LoadContextField(IsLinearField);
            Emitter.Emit(LocalOperation.Store, isFlat);
            Emitter.EmitConstant(0);
            Emitter.Emit(LocalOperation.Store, first);
            Emitter.EmitConstant(0);
            Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
            Emitter.Emit(LocalOperation.Store, laneOffsets);

            // In a group with rows each lane has its own
            var done = Emitter.DeclareLabel();
            Emitter.Emit(LocalOperation.Load, isFlat);
            Emitter.Emit(OpCodes.Brtrue, done);
            EmitGroupIndexByDivision(dimension);
            Emitter.Emit(LocalOperation.Store, laneOffsets);
            Emitter.Emit(LocalOperation.Load, laneOffsets);
            Specializer.FirstLane32(Emitter);
            Emitter.Emit(LocalOperation.Store, first);
            Emitter.Emit(LocalOperation.Load, laneOffsets);
            Emitter.Emit(LocalOperation.Load, first);
            Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.I);
            Specializer.BinaryOperation32(
                Emitter,
                BinaryArithmeticKind.Sub,
                VelocityWarpOperationMode.I);
            Emitter.Emit(LocalOperation.Store, laneOffsets);
            Emitter.MarkLabel(done);

            EmitGridIndexScalar(dimension);
            LoadContextField(GetGroupDimField(dimension));
            Emitter.Emit(OpCodes.Mul);
            Emitter.Emit(LocalOperation.Load, first);
            Emitter.Emit(OpCodes.Add);
            return new LineOrigin(isFlat, laneOffsets);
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

            LoadCoveredInGroupScalar();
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
