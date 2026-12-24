// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2022 ILGPU Project
//                                    www.ilgpu.net
//
// File: Convert.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Util;
using System;

namespace ILGPU.IR.Construction
{
    partial class IRBuilder
    {
        /// <summary>
        /// True for the 8 / 16-bit integer types, which the IL evaluation stack holds
        /// extended to 32 bits by their own sign.
        /// </summary>
        private static bool IsNarrowInt(BasicValueType type) =>
            type == BasicValueType.Int8 || type == BasicValueType.Int16;

        /// <summary>
        /// Creates a convert operation to a 32bit integer.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="node">The operand.</param>
        /// <returns>A node that represents the convert operation.</returns>
        public ValueReference CreateConvertToInt32(
            Location location,
            Value node) =>
            CreateConvert(location, node, BasicValueType.Int32);

        /// <summary>
        /// Creates a convert operation to a 64bit integer.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="node">The operand.</param>
        /// <returns>A node that represents the convert operation.</returns>
        public ValueReference CreateConvertToInt64(
            Location location,
            Value node) =>
            CreateConvert(location, node, BasicValueType.Int64);

        /// <summary>
        /// Creates a convert operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="node">The operand.</param>
        /// <param name="basicValueType">The target basic value type.</param>
        /// <returns>A node that represents the convert operation.</returns>
        public ValueReference CreateConvert(
            Location location,
            Value node,
            BasicValueType basicValueType) =>
            CreateConvert(
                location,
                node,
                GetPrimitiveType(basicValueType));

        /// <summary>
        /// Creates a convert operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="node">The operand.</param>
        /// <param name="targetType">The target type.</param>
        /// <returns>A node that represents the convert operation.</returns>
        public ValueReference CreateConvert(
            Location location,
            Value node,
            TypeNode targetType) =>
            CreateConvert(
                location,
                node,
                targetType,
                ConvertFlags.None);

        /// <summary>
        /// Creates a convert operation.
        /// </summary>
        /// <param name="location">The current location.</param>
        /// <param name="node">The operand.</param>
        /// <param name="targetType">The target type.</param>
        /// <param name="flags">Operation flags.</param>
        /// <returns>A node that represents the convert operation.</returns>
        public ValueReference CreateConvert(
            Location location,
            Value node,
            TypeNode targetType,
            ConvertFlags flags)
        {
            bool isSourceUnsigned = (flags & ConvertFlags.SourceUnsigned) ==
                ConvertFlags.SourceUnsigned;
            bool isTargetUnsigned = (flags & ConvertFlags.TargetUnsigned) ==
                ConvertFlags.TargetUnsigned;

            // Check for identity conversions
            if (node.Type == targetType)
            {
                // An 8 / 16-bit conversion result keeps its bits under a sign change,
                // but its sign decides how it is widened later ((ushort)(short)x is
                // zero-extended): re-derive the narrowing with the requested result sign.
                // Only from an INTEGER source: narrowing an integer keeps its low bits
                // whatever the sign, but a float narrowed to u8 and to s8 are different
                // values (PTX's float-to-s8 cvt saturates 200f to 127). A store (stind /
                // stobj) carries no sign and asks for the stored type without flags, so
                // `byteView[i] = (byte)200f` stored 127 on CUDA and `(ushort)50000f`
                // stored 32767 on CUDA and OpenCL (5.4.60). A float-sourced narrowing
                // stays as it is: every widening of it states its own source sign.
                if (node is ConvertValue sameType &&
                    IsNarrowInt(node.BasicValueType) &&
                    sameType.IsResultUnsigned != isTargetUnsigned &&
                    sameType.Value.Type != targetType &&
                    sameType.Value.BasicValueType.IsInt())
                {
                    return Append(new ConvertValue(
                        GetInitializer(location),
                        sameType.Value,
                        targetType,
                        sameType.Flags & ConvertFlags.SourceUnsigned |
                        flags & ConvertFlags.TargetUnsigned));
                }
                return node;
            }

            // Check for int to pointer casts
            if (targetType is PointerType pointerType &&
                pointerType.ElementType.IsVoidType)
            {
                return CreateIntAsPointerCast(
                    location,
                    node);
            }

            location.Assert(targetType.BasicValueType != BasicValueType.None);
            if (!(targetType is PrimitiveType targetPrimitiveType))
            {
                throw location.GetNotSupportedException(
                    ErrorMessages.NotSupportedConversion,
                    node.Type,
                    targetType);
            }

            // Match nested conversions
            if (node is ConvertValue convert)
            {
                var sourceBasicType = convert.BasicValueType;
                var targetBasicType = targetPrimitiveType.BasicValueType;
                var innerBasicType = convert.Value.BasicValueType;

                // The new conversion's source is the existing conversion's result,
                // widened with the requested sign: the caller knows the managed type
                // it reads that result as (IL conv.u8 / conv.r.un read the stack value
                // unsigned; a byte call result or load is zero-extended). The result's
                // own sign can differ: a narrowing re-derived for a signed target, or
                // the narrowing of a method's return value, leaves it signed while
                // the caller reads a byte.
                bool outerSourceUnsigned = isSourceUnsigned;
                // A folded conversion starts from the existing conversion's source.
                ConvertFlags foldedFlags =
                    convert.Flags & ConvertFlags.SourceUnsigned |
                    flags & ~ConvertFlags.SourceUnsigned;

                var canSimplify = false;
                if (sourceBasicType == targetBasicType)
                {
                    // The target conversion is the same basic type as the existing
                    // conversion. This indicates a sign change, because we have
                    // already handled identity conversions: convert the existing
                    // conversion's source directly, with its source sign.
                    canSimplify = true;
                }
                else if (targetBasicType.IsInt() && sourceBasicType.IsInt())
                {
                    // Both conversions are integer conversions of different sizes.
                    //
                    // An existing widening followed by a narrowing, or by a conversion
                    // to the same size, is one conversion of the inner value. A
                    // widening followed by a further widening is one only when both
                    // extend the same way: a zero-extended value has a clear top bit,
                    // so any extension of it is a zero extension; a sign-extended one
                    // stays sign-extended only if the second widening is signed too
                    // ((long)(uint)(short)x zero-extends a sign-extended short).
                    //
                    // An existing narrowing followed by a smaller narrowing truncates
                    // in one hit; followed by a widening it cannot be simplified.
                    if (innerBasicType < sourceBasicType)
                    {
                        canSimplify = targetBasicType <= sourceBasicType ||
                            convert.IsSourceUnsigned ||
                            !outerSourceUnsigned;
                    }
                    else
                    {
                        // NOT through a float: (byte)(int)f truncates the float to an int, then
                        // keeps the low 8 bits; one float-to-8-bit conversion is a different
                        // operation (PTX cvt saturates to the 8-bit range: 254.9f became 127 on
                        // CUDA, SpawnDev.Codecs' float RGB -> RGBA8, Geordi 2026-11-12), and
                        // (int)(long)d differs from (int)d beyond the int range. The float types
                        // sort after the integers, so a float source landed in this branch.
                        canSimplify = !innerBasicType.IsFloat() &&
                            innerBasicType > sourceBasicType &&
                            targetBasicType < sourceBasicType;
                    }
                }
                else if (innerBasicType.IsInt() &&
                    sourceBasicType.IsFloat() && targetBasicType.IsFloat() &&
                    targetBasicType < sourceBasicType)
                {
                    // Collapse int → float64 → float32 (and similar) into a direct
                    // int → float32 conversion. This avoids introducing an
                    // unnecessary fp64 dependency that breaks on devices without
                    // double-precision support (upstream fix for #1309).
                    canSimplify = true;
                }

                return canSimplify
                    ? CreateConvert(
                        location,
                        convert.Value,
                        targetType,
                        foldedFlags)
                    : (ValueReference)Append(new ConvertValue(
                        GetInitializer(location),
                        node,
                        targetType,
                        (outerSourceUnsigned
                            ? ConvertFlags.SourceUnsigned
                            : ConvertFlags.None) |
                        flags & ~ConvertFlags.SourceUnsigned));
            }

            // Match X to bool
            if (targetPrimitiveType.IsBool)
            {
                return CreateCompare(
                    location,
                    node,
                    CreatePrimitiveValue(
                        location,
                        node.BasicValueType,
                        0),
                    CompareKind.NotEqual);
            }
            // Match bool to X (a constant bool is folded below)
            else if (node.BasicValueType == BasicValueType.Int1 &&
                node is not PrimitiveValue)
            {
                // The number 1 of the target type: the raw value 1 of a float type
                // is not 1.0 but the smallest number above zero
                return CreatePredicate(
                    location,
                    node,
                    CreateConvert(
                        location,
                        CreatePrimitiveValue(location, true),
                        targetPrimitiveType),
                    CreateConvert(
                        location,
                        CreatePrimitiveValue(location, false),
                        targetPrimitiveType));
            }


            // Match primitive types
            if (node is PrimitiveValue value)
            {
                var targetBasicValueType = targetType.BasicValueType;

                // Packed 4-bit (QInt4/QUInt4) constant: its raw value is the unextended nibble, so it
                // can't share the Int8/16/32/64 source cases (those read the raw bits). Sign-/zero-
                // extend to an Int32 constant and re-convert from there - the Int32 source case then
                // produces any target. (int)QInt4 sign-extends; (int)QUInt4 zero-extends.
                if (value.BasicValueType == BasicValueType.QInt4)
                {
                    int extended = isSourceUnsigned
                        ? (int)value.QUInt4Value
                        : (int)value.QInt4Value;
                    return CreateConvert(
                        location,
                        CreatePrimitiveValue(location, extended),
                        targetType,
                        flags & ~ConvertFlags.SourceUnsigned);
                }

                switch (value.BasicValueType)
                {
                    case BasicValueType.Int1:
                        return targetBasicValueType switch
                        {
                            BasicValueType.Float16 => CreatePrimitiveValue(
                                location,
                                value.Int1Value ? Half.One : Half.Zero),
                            BasicValueType.BFloat16 => CreatePrimitiveValue(
                                location,
                                value.Int1Value ? (BFloat16)1f : (BFloat16)0f),
                            BasicValueType.Float8E4M3 => CreatePrimitiveValue(
                                location,
                                value.Int1Value ? (Float8E4M3)1f : (Float8E4M3)0f),
                            BasicValueType.Float8E5M2 => CreatePrimitiveValue(
                                location,
                                value.Int1Value ? (Float8E5M2)1f : (Float8E5M2)0f),
                            BasicValueType.Float4E2M1 => CreatePrimitiveValue(
                                location,
                                value.Int1Value ? (Float4E2M1)1f : (Float4E2M1)0f),
                            BasicValueType.Float32 => CreatePrimitiveValue(
                                location,
                                Convert.ToSingle(value.Int1Value)),
                            BasicValueType.Float64 => CreatePrimitiveValue(
                                location,
                                Convert.ToDouble(value.Int1Value)),
                            _ => CreatePrimitiveValue(
                                location,
                                targetBasicValueType,
                                value.Int1Value ? 1 : 0),
                        };
                    case BasicValueType.Int8:
                    case BasicValueType.Int16:
                    case BasicValueType.Int32:
                    case BasicValueType.Int64:
                        // Read the constant AT ITS OWN WIDTH, signed or unsigned. ⚠️ Not UInt64Value /
                        // Int64Value: the raw value of an Int32 constant is its sign-extended long, so the
                        // uint 3000000000 (raw -1294967296) folded to (ulong)-1294967296 = 1.8446744E+19
                        // under conv.r.un (Lore, SpawnGen Film Grain shader, 2026-11-08). The integer-target
                        // default case below was already width-aware.
                        long signedSource = value.BasicValueType switch
                        {
                            BasicValueType.Int8 => value.Int8Value,
                            BasicValueType.Int16 => value.Int16Value,
                            BasicValueType.Int32 => value.Int32Value,
                            _ => value.Int64Value,
                        };
                        ulong unsignedSource = value.BasicValueType switch
                        {
                            BasicValueType.Int8 => value.UInt8Value,
                            BasicValueType.Int16 => value.UInt16Value,
                            BasicValueType.Int32 => value.UInt32Value,
                            _ => value.UInt64Value,
                        };
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Float16:
                                return isSourceUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        (Half)unsignedSource)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        (Half)signedSource);
                            case BasicValueType.BFloat16:
                                return isSourceUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        (BFloat16)(float)unsignedSource)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        (BFloat16)(float)signedSource);
                            case BasicValueType.Float8E4M3:
                                return isSourceUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        (Float8E4M3)(float)unsignedSource)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        (Float8E4M3)(float)signedSource);
                            case BasicValueType.Float8E5M2:
                                return isSourceUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        (Float8E5M2)(float)unsignedSource)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        (Float8E5M2)(float)signedSource);
                            case BasicValueType.Float4E2M1:
                                return isSourceUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        (Float4E2M1)(float)unsignedSource)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        (Float4E2M1)(float)signedSource);
                            case BasicValueType.Float32:
                                return isSourceUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        Convert.ToSingle(unsignedSource))
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        Convert.ToSingle(signedSource));
                            case BasicValueType.Float64:
                                return isSourceUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        Convert.ToDouble(unsignedSource))
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        Convert.ToDouble(signedSource));
                            default:
                                var rawValue = value.BasicValueType switch
                                {
                                    BasicValueType.Int8 => isSourceUnsigned
                                        ? (long)value.UInt8Value
                                        : value.Int8Value,
                                    BasicValueType.Int16 => isSourceUnsigned
                                        ? (long)value.UInt16Value
                                        : value.Int16Value,
                                    BasicValueType.Int32 => isSourceUnsigned
                                        ? (long)value.UInt32Value
                                        : value.Int32Value,
                                    BasicValueType.Int64 => isSourceUnsigned
                                        ? (long)value.UInt64Value
                                        : value.Int64Value,
                                    _ => throw location.GetNotSupportedException(
                                        ErrorMessages.NotSupportedConversion,
                                        value.BasicValueType,
                                        targetBasicValueType)
                                };
                                return CreatePrimitiveValue(
                                    location,
                                    targetBasicValueType,
                                    rawValue);
                        }
                    case BasicValueType.Float16:
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Int1:
                                return CreatePrimitiveValue(
                                    location,
                                    targetBasicValueType,
                                    Half.IsZero(value.Float16Value) ? 0 : 1);
                            case BasicValueType.Int8:
                            case BasicValueType.Int16:
                            case BasicValueType.Int32:
                            case BasicValueType.Int64:
                                return isTargetUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(ulong)value.Float16Value)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)value.Float16Value);
                            case BasicValueType.BFloat16:
                                return CreatePrimitiveValue(
                                    location,
                                    (BFloat16)(float)value.Float16Value);
                            case BasicValueType.Float8E4M3:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E4M3)(float)value.Float16Value);
                            case BasicValueType.Float8E5M2:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E5M2)(float)value.Float16Value);
                            case BasicValueType.Float4E2M1:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float4E2M1)(float)value.Float16Value);
                            case BasicValueType.Float32:
                                return CreatePrimitiveValue(
                                    location,
                                    (float)value.Float16Value);
                            case BasicValueType.Float64:
                                return CreatePrimitiveValue(
                                    location,
                                    (double)value.Float16Value);
                        }
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.BasicValueType,
                            targetBasicValueType);
                    case BasicValueType.BFloat16:
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Int1:
                                return CreatePrimitiveValue(
                                    location,
                                    targetBasicValueType,
                                    BFloat16.IsZero(value.BFloat16Value) ? 0 : 1);
                            case BasicValueType.Int8:
                            case BasicValueType.Int16:
                            case BasicValueType.Int32:
                            case BasicValueType.Int64:
                                return isTargetUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(ulong)(float)value.BFloat16Value)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(float)value.BFloat16Value);
                            case BasicValueType.Float16:
                                return CreatePrimitiveValue(
                                    location,
                                    (Half)(float)value.BFloat16Value);
                            case BasicValueType.Float8E4M3:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E4M3)(float)value.BFloat16Value);
                            case BasicValueType.Float8E5M2:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E5M2)(float)value.BFloat16Value);
                            case BasicValueType.Float4E2M1:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float4E2M1)(float)value.BFloat16Value);
                            case BasicValueType.Float32:
                                return CreatePrimitiveValue(
                                    location,
                                    (float)value.BFloat16Value);
                            case BasicValueType.Float64:
                                return CreatePrimitiveValue(
                                    location,
                                    (double)value.BFloat16Value);
                        }
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.BasicValueType,
                            targetBasicValueType);
                    case BasicValueType.Float8E4M3:
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Int1:
                                return CreatePrimitiveValue(
                                    location,
                                    targetBasicValueType,
                                    Float8E4M3.IsZero(value.Float8E4M3Value) ? 0 : 1);
                            case BasicValueType.Int8:
                            case BasicValueType.Int16:
                            case BasicValueType.Int32:
                            case BasicValueType.Int64:
                                return isTargetUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(ulong)(float)value.Float8E4M3Value)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(float)value.Float8E4M3Value);
                            case BasicValueType.Float16:
                                return CreatePrimitiveValue(
                                    location,
                                    (Half)(float)value.Float8E4M3Value);
                            case BasicValueType.BFloat16:
                                return CreatePrimitiveValue(
                                    location,
                                    (BFloat16)(float)value.Float8E4M3Value);
                            case BasicValueType.Float8E5M2:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E5M2)(float)value.Float8E4M3Value);
                            case BasicValueType.Float4E2M1:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float4E2M1)(float)value.Float8E4M3Value);
                            case BasicValueType.Float32:
                                return CreatePrimitiveValue(
                                    location,
                                    (float)value.Float8E4M3Value);
                            case BasicValueType.Float64:
                                return CreatePrimitiveValue(
                                    location,
                                    (double)value.Float8E4M3Value);
                        }
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.BasicValueType,
                            targetBasicValueType);
                    case BasicValueType.Float8E5M2:
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Int1:
                                return CreatePrimitiveValue(
                                    location,
                                    targetBasicValueType,
                                    Float8E5M2.IsZero(value.Float8E5M2Value) ? 0 : 1);
                            case BasicValueType.Int8:
                            case BasicValueType.Int16:
                            case BasicValueType.Int32:
                            case BasicValueType.Int64:
                                return isTargetUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(ulong)(float)value.Float8E5M2Value)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(float)value.Float8E5M2Value);
                            case BasicValueType.Float16:
                                return CreatePrimitiveValue(
                                    location,
                                    (Half)(float)value.Float8E5M2Value);
                            case BasicValueType.BFloat16:
                                return CreatePrimitiveValue(
                                    location,
                                    (BFloat16)(float)value.Float8E5M2Value);
                            case BasicValueType.Float8E4M3:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E4M3)(float)value.Float8E5M2Value);
                            case BasicValueType.Float4E2M1:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float4E2M1)(float)value.Float8E5M2Value);
                            case BasicValueType.Float32:
                                return CreatePrimitiveValue(
                                    location,
                                    (float)value.Float8E5M2Value);
                            case BasicValueType.Float64:
                                return CreatePrimitiveValue(
                                    location,
                                    (double)value.Float8E5M2Value);
                        }
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.BasicValueType,
                            targetBasicValueType);
                    case BasicValueType.Float4E2M1:
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Int1:
                                return CreatePrimitiveValue(
                                    location,
                                    targetBasicValueType,
                                    Float4E2M1.IsZero(value.Float4E2M1Value) ? 0 : 1);
                            case BasicValueType.Int8:
                            case BasicValueType.Int16:
                            case BasicValueType.Int32:
                            case BasicValueType.Int64:
                                return isTargetUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(ulong)(float)value.Float4E2M1Value)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(float)value.Float4E2M1Value);
                            case BasicValueType.Float16:
                                return CreatePrimitiveValue(
                                    location,
                                    (Half)(float)value.Float4E2M1Value);
                            case BasicValueType.BFloat16:
                                return CreatePrimitiveValue(
                                    location,
                                    (BFloat16)(float)value.Float4E2M1Value);
                            case BasicValueType.Float8E4M3:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E4M3)(float)value.Float4E2M1Value);
                            case BasicValueType.Float8E5M2:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E5M2)(float)value.Float4E2M1Value);
                            case BasicValueType.Float32:
                                return CreatePrimitiveValue(
                                    location,
                                    (float)value.Float4E2M1Value);
                            case BasicValueType.Float64:
                                return CreatePrimitiveValue(
                                    location,
                                    (double)value.Float4E2M1Value);
                        }
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.BasicValueType,
                            targetBasicValueType);
                    case BasicValueType.Float32:
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Int1:
                                return CreatePrimitiveValue(
                                    location,
                                    targetBasicValueType,
                                    value.Float32Value != 0.0f ? 1 : 0);
                            case BasicValueType.Int8:
                            case BasicValueType.Int16:
                            case BasicValueType.Int32:
                            case BasicValueType.Int64:
                                return isTargetUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(ulong)value.Float32Value)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)value.Float32Value);
                            case BasicValueType.Float16:
                                return CreatePrimitiveValue(
                                    location,
                                    (Half)value.Float32Value);
                            case BasicValueType.BFloat16:
                                return CreatePrimitiveValue(
                                    location,
                                    (BFloat16)value.Float32Value);
                            case BasicValueType.Float8E4M3:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E4M3)value.Float32Value);
                            case BasicValueType.Float8E5M2:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E5M2)value.Float32Value);
                            case BasicValueType.Float4E2M1:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float4E2M1)value.Float32Value);
                            case BasicValueType.Float64:
                                return CreatePrimitiveValue(
                                    location,
                                    (double)value.Float32Value);
                        }
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.BasicValueType,
                            targetBasicValueType);
                    case BasicValueType.Float64:
                        switch (targetBasicValueType)
                        {
                            case BasicValueType.Int1:
                            case BasicValueType.Int8:
                            case BasicValueType.Int16:
                            case BasicValueType.Int32:
                            case BasicValueType.Int64:
                                return isTargetUnsigned
                                    ? CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)(ulong)value.Float64Value)
                                    : (ValueReference)CreatePrimitiveValue(
                                        location,
                                        targetBasicValueType,
                                        (long)value.Float64Value);
                            case BasicValueType.Float16:
                                return CreatePrimitiveValue(
                                    location,
                                    (Half)value.Float64Value);
                            case BasicValueType.BFloat16:
                                return CreatePrimitiveValue(
                                    location,
                                    (BFloat16)value.Float64Value);
                            case BasicValueType.Float8E4M3:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E4M3)(float)value.Float64Value);
                            case BasicValueType.Float8E5M2:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float8E5M2)(float)value.Float64Value);
                            case BasicValueType.Float4E2M1:
                                return CreatePrimitiveValue(
                                    location,
                                    (Float4E2M1)(float)value.Float64Value);
                            case BasicValueType.Float32:
                                return CreatePrimitiveValue(
                                    location,
                                    (float)value.Float64Value);
                        }
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.BasicValueType,
                            targetBasicValueType);
                    default:
                        throw location.GetNotSupportedException(
                            ErrorMessages.NotSupportedConversion,
                            value.Type,
                            targetType);
                }
            }

            return Append(new ConvertValue(
                GetInitializer(location),
                node,
                targetType,
                flags));
        }
    }
}
