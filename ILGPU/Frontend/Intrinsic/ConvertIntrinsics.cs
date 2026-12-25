// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2020-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: ConvertIntrinsics.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Reflection;

namespace ILGPU.Frontend.Intrinsic
{
    /// <summary>
    /// Marks compare intrinsics that are built in.
    /// </summary>
    [AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
    sealed class ConvertIntriniscAttribute : IntrinsicAttribute
    {
        public ConvertIntriniscAttribute()
            : this(ConvertFlags.None)
        { }

        public ConvertIntriniscAttribute(ConvertFlags intrinsicFlags)
        {
            IntrinsicFlags = intrinsicFlags;
        }

        public override IntrinsicType Type => IntrinsicType.Convert;

        /// <summary>
        /// Returns the associated intrinsic flags.
        /// </summary>
        public ConvertFlags IntrinsicFlags { get; }
    }

    partial class Intrinsics
    {
        /// <summary>
        /// Handles convert operations.
        /// </summary>
        /// <param name="context">The current invocation context.</param>
        /// <param name="attribute">The intrinsic attribute.</param>
        /// <returns>The resulting value.</returns>
        private static ValueReference HandleConvertOperation(
            ref InvocationContext context,
            ConvertIntriniscAttribute attribute)
        {
            var returnType = context.Method.GetReturnType();
            var typeNode = context.Builder.CreateType(returnType);
            return context.Builder.CreateConvert(
                context.Location,
                context[0],
                typeNode,
                GetConvertIntrinsicFlags(context.Method, attribute));
        }

        /// <summary>
        /// Resolves the signedness of a convert intrinsic. Explicit attribute flags are
        /// used verbatim. Without them, the signedness follows the method's INSTANTIATED
        /// managed signature: an unsigned integer source parameter (byte / ushort / uint /
        /// ulong) adds <see cref="ConvertFlags.SourceUnsigned"/>, an unsigned integer
        /// return type adds <see cref="ConvertFlags.TargetUnsigned"/>.
        /// </summary>
        /// <remarks>
        /// The IR types carry no sign (byte and sbyte are both Int8), so a flag-less
        /// convert is a SIGNED convert. A generic convert intrinsic cannot declare flags
        /// for a T it does not know: PrecisionConvert.ConvertToSingle&lt;byte&gt; turned
        /// the byte 200 into -56f on CUDA, OpenCL, WebGPU, WebGL and Wasm (Velocity in a
        /// generic dequant; the CPU accelerator runs the managed body and was right; Tuvok's
        /// ML uint8 dequant, 2026-11-30). Every non-generic convert intrinsic without
        /// flags converts from and to signed or float types (sbyte/short/int/long/float/double/Half/BFloat16/FP8/
        /// FP4/QInt4/QUInt4), so the derivation resolves to None for each of them; the
        /// ones over unsigned types declare their flags and keep them. QUInt4 is
        /// deliberately NOT derived as an unsigned target: (QUInt4)(int)value keeps the low
        /// nibble of a negative value, an unsigned float-to-int convert would saturate it
        /// to 0. It is not an INumber, so no generic convert intrinsic instantiates on it.
        /// </remarks>
        private static ConvertFlags GetConvertIntrinsicFlags(
            MethodBase method,
            ConvertIntriniscAttribute attribute)
        {
            if (attribute.IntrinsicFlags != ConvertFlags.None)
                return attribute.IntrinsicFlags;

            var flags = ConvertFlags.None;
            var parameters = method.GetParameters();
            if (method.IsStatic && parameters.Length == 1 &&
                IsUnsignedIntegerPrimitive(parameters[0].ParameterType))
            {
                flags |= ConvertFlags.SourceUnsigned;
            }
            if (IsUnsignedIntegerPrimitive(method.GetReturnType()))
                flags |= ConvertFlags.TargetUnsigned;
            return flags;
        }

        /// <summary>
        /// Returns true for the unsigned integer primitives byte, ushort, char, uint and
        /// ulong.
        /// </summary>
        private static bool IsUnsignedIntegerPrimitive(Type type) =>
            Type.GetTypeCode(type) switch
            {
                TypeCode.Byte or TypeCode.UInt16 or TypeCode.Char or
                TypeCode.UInt32 or TypeCode.UInt64 => true,
                _ => false,
            };
    }
}
