// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLCodeGenerator.Values.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Runtime.OpenCL;
using ILGPU.Util;
using System;
using System.Runtime.CompilerServices;

namespace ILGPU.Backends.OpenCL
{
    partial class CLCodeGenerator
    {
        /// <summary cref="IBackendCodeGenerator.GenerateCode(MethodCall)"/>
        public void GenerateCode(MethodCall methodCall)
        {
            var target = methodCall.Target;
            var returnType = target.ReturnType;

            StatementEmitter statementEmitter;
            if (!returnType.IsVoidType)
            {
                var returnValue = Allocate(methodCall);
                statementEmitter = BeginStatement(returnValue);
                statementEmitter.AppendCommand(GetMethodName(target));
            }
            else
            {
                statementEmitter = BeginStatement(GetMethodName(target));
            }

            // Append arguments
            statementEmitter.BeginArguments();
            foreach (var argument in methodCall)
            {
                var variable = Load(argument);
                statementEmitter.AppendArgument(variable);
            }
            if (FunctionSharedArrays.TryGetValue(target, out var sharedArrays))
            {
                foreach (var allocaInfo in sharedArrays)
                {
                    statementEmitter.AppendArgument(
                        GetSharedMemoryAllocationVariable(allocaInfo));
                    if (allocaInfo.IsDynamicArray)
                    {
                        statementEmitter.AppendArgument(
                            GetSharedMemoryAllocationLengthVariable(allocaInfo));
                    }
                }
            }
            statementEmitter.EndArguments();

            // End call
            statementEmitter.Finish();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(Parameter)"/>
        public void GenerateCode(Parameter parameter)
        {
            // Parameters are already assigned to variables
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(PhiValue)"/>
        public void GenerateCode(PhiValue phiValue)
        {
            // Phi values are already assigned to variables
        }

        /// <summary>
        /// The type an integer +, -, *, &lt;&lt; or unary - of <paramref name="type"/> has to be computed in so that it
        /// wraps around, as the same operation does in .NET (unchecked) and on every other backend.
        /// </summary>
        /// <remarks>
        /// In OpenCL C, as in C, the overflow of a SIGNED integer operation is undefined, and a compiler may assume it
        /// never happens: NVIDIA's deleted the mask of <c>(x * 1664525 + 1013904223) &amp; 0x7FFFFFFF</c> (a product
        /// and a sum of non-negative values "cannot" be negative) and folded <c>(x + y) &lt; x</c> to
        /// <c>y &lt; 0</c> (2026-11-13, BackendTestBase.IntegerWraparound). Unsigned arithmetic is defined to wrap, and
        /// the conversion back to the signed type keeps the bits. The 8 and 16 bit types, unsigned ones included, are
        /// promoted to <c>int</c> by C before the operation (65535 * 65535 overflows it), so they go through
        /// <c>uint</c> too.
        /// </remarks>
        /// <returns>False when the operation wraps as it is (32 and 64 bit unsigned) or is not an integer one.</returns>
        private static bool TryGetWrappingType(
            ArithmeticBasicValueType type,
            out ArithmeticBasicValueType wrappingType)
        {
            switch (type)
            {
                case ArithmeticBasicValueType.Int8:
                case ArithmeticBasicValueType.Int16:
                case ArithmeticBasicValueType.Int32:
                case ArithmeticBasicValueType.UInt8:
                case ArithmeticBasicValueType.UInt16:
                    wrappingType = ArithmeticBasicValueType.UInt32;
                    return true;
                case ArithmeticBasicValueType.Int64:
                    wrappingType = ArithmeticBasicValueType.UInt64;
                    return true;
                default:
                    wrappingType = type;
                    return false;
            }
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(UnaryArithmeticValue)"/>
        public void GenerateCode(UnaryArithmeticValue value)
        {
            var argument = Load(value.Value);
            var target = Allocate(
                value,
                value.BasicValueType == BasicValueType.Int1
                ? ArithmeticBasicValueType.UInt1 : value.ArithmeticBasicValueType);

            using var statement = BeginStatement(target);
            if (value.BasicValueType != BasicValueType.Int1)
                statement.AppendCast(value.ArithmeticBasicValueType);
            var operation = CLInstructions.GetArithmeticOperation(
                value.Kind,
                value.ArithmeticBasicValueType,
                out bool isFunction);

            // -x of the smallest signed value overflows: negate in the unsigned type (see TryGetWrappingType)
            var operandType = value.ArithmeticBasicValueType;
            if (value.Kind == UnaryArithmeticKind.Neg && !isFunction)
                TryGetWrappingType(operandType, out operandType);

            if (isFunction)
                statement.AppendCommand(operation);
            statement.BeginArguments();
            if (!isFunction)
                statement.AppendCommand(operation);

            statement.AppendCast(operandType);
            statement.AppendArgument(argument);
            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(BinaryArithmeticValue)"/>
        public void GenerateCode(BinaryArithmeticValue value)
        {
            var left = Load(value.Left);
            var right = Load(value.Right);

            var target = Allocate(value, value.ArithmeticBasicValueType);
            using var statement = BeginStatement(target);
            statement.AppendCast(value.ArithmeticBasicValueType);
            var operation = CLInstructions.GetArithmeticOperation(
                value.Kind,
                value.BasicValueType.IsFloat(),
                out bool isFunction);
            // "/" is correctly rounded where the device can (CLKernel.LoadKernel)
            if (value.IsApproximate && value.Kind == BinaryArithmeticKind.Div &&
                value.BasicValueType == BasicValueType.Float32)
                (operation, isFunction) = ("native_divide", true);

            // Integer +, -, * and << wrap around: computed in the unsigned type (see TryGetWrappingType), the cast in
            // front of the expression converts the result back
            var operandType = value.ArithmeticBasicValueType;
            if (!isFunction &&
                (value.Kind == BinaryArithmeticKind.Add ||
                value.Kind == BinaryArithmeticKind.Sub ||
                value.Kind == BinaryArithmeticKind.Mul ||
                value.Kind == BinaryArithmeticKind.Shl))
            {
                TryGetWrappingType(operandType, out operandType);
            }

            if (isFunction)
            {
                statement.AppendCommand(operation);
                statement.BeginArguments();
            }
            else
            {
                statement.OpenParen();
            }

            statement.AppendCast(operandType);
            statement.AppendArgument(left);

            if (!isFunction)
                statement.AppendCommand(operation);

            statement.AppendArgument();
            statement.AppendCast(operandType);
            statement.Append(right);

            if (isFunction)
                statement.EndArguments();
            else
                statement.CloseParen();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(TernaryArithmeticValue)"/>
        public void GenerateCode(TernaryArithmeticValue value)
        {
            if (!CLInstructions.TryGetArithmeticOperation(
                value.Kind,
                value.BasicValueType.IsFloat(),
                out string? operation))
            {
                throw new InvalidCodeGenerationException();
            }

            var first = Load(value.First);
            var second = Load(value.Second);
            var third = Load(value.Third);

            var target = Allocate(value, value.ArithmeticBasicValueType);
            using var statement = BeginStatement(target);
            statement.AppendCast(value.ArithmeticBasicValueType);
            statement.AppendCommand(operation);
            statement.BeginArguments();

            statement.AppendArgument();
            statement.AppendCast(value.ArithmeticBasicValueType);
            statement.Append(first);

            statement.AppendArgument();
            statement.AppendCast(value.ArithmeticBasicValueType);
            statement.Append(second);

            statement.AppendArgument();
            statement.AppendCast(value.ArithmeticBasicValueType);
            statement.Append(third);

            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(CompareValue)"/>
        public void GenerateCode(CompareValue value)
        {
            var left = Load(value.Left);
            var right = Load(value.Right);

            var target = Allocate(value);
            using var statement = BeginStatement(target);
            statement.AppendCast(value.CompareType);
            statement.AppendArgument(left);
            statement.AppendCommand(
                CLInstructions.GetCompareOperation(
                    value.Kind));
            statement.AppendCast(value.CompareType);
            statement.AppendArgument(right);
            // IEEE 754 unordered float compare: NaN forces TRUE.
            // ILGPU's IR negates `clt + brfalse` to `cge + brtrue [Unordered]`;
            // OpenCL C `>=` is ordered (FALSE for NaN) so without the OR with
            // isunordered(), the negated branch sets bits for NaN inputs
            // (DoubleNaNComparisonTest 2026-04-29). NotEqual is already TRUE
            // for NaN under ordered semantics, so it is excluded.
            if (value.IsUnsignedOrUnordered &&
                value.Left.BasicValueType.IsFloat() &&
                value.Kind != CompareKind.NotEqual)
            {
                statement.AppendCommand("||");
                // both in the compared type: isunordered(half, float) is ambiguous
                statement.AppendCommand("isunordered(");
                statement.AppendCast(value.CompareType);
                statement.AppendArgument(left);
                statement.AppendCommand(",");
                statement.AppendCast(value.CompareType);
                statement.AppendArgument(right);
                statement.AppendCommand(")");
            }
        }

        /// <summary>
        /// Rounds the result of an arithmetic operation (or an intrinsic) whose type OpenCL holds in a float (bf16, FP8,
        /// FP4, and Half without cl_khr_fp16) to that type, in place: the operation ran in float and the managed operator
        /// rounds its result ((T)((float)a op (float)b)). Without it Half and bf16 sums stayed float-exact until a store
        /// (OpenCL: 3,344 of 4,096 Half sums differed from .NET; LowPrecisionArithmetic_HalfAndBFloat16_RoundEachResult).
        /// </summary>
        internal void RoundLowPrecisionResult(Value value)
        {
            if (value is not (ArithmeticValue or MethodCall))
                return;
            string? roundTrip = value.BasicValueType switch
            {
                BasicValueType.Float16 when !TypeGenerator.Capabilities.Float16Native => "_f32_round_half({0})",
                BasicValueType.BFloat16 => "_bf16_bits_to_f32(_f32_to_bf16_bits({0}))",
                BasicValueType.Float8E4M3 => "_e4m3_bits_to_f32(_f32_to_e4m3_bits({0}))",
                BasicValueType.Float8E5M2 => "_e5m2_bits_to_f32(_f32_to_e5m2_bits({0}))",
                BasicValueType.Float4E2M1 => "_e2m1_bits_to_f32(_f32_to_e2m1_bits({0}))",
                _ => null,
            };
            if (roundTrip is null)
                return;
            var variable = Load(value);
            // Reassign the existing variable (no second declaration), as Move does.
            using var statement = new StatementEmitter(this);
            statement.AppendTarget(variable, false);
            statement.AppendCommand(string.Format(System.Globalization.CultureInfo.InvariantCulture, roundTrip, variable));
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(ConvertValue)"/>
        public void GenerateCode(ConvertValue value)
        {
            var sourceValue = Load(value.Value);

            var target = Allocate(value, value.TargetType);
            using var statement = BeginStatement(target);

            // EMULATED HALF (no cl_khr_fp16): a Half value lives in a float, so `(float)(float)x` did not round at all
            // and float -> Half -> float was the identity (SpawnDev.ILGPU.ML's exact fp16 hi + lo split got lo = 0 for
            // every weight; CUDA rounds). Round to fp16 (nearest even) through vstore_half_rte, as .NET does; a double
            // rounds once (_f64_round_half) when the program has fp64.
            if (value.TargetType == ArithmeticBasicValueType.Float16
                && value.Value.BasicValueType != BasicValueType.Float16
                && !TypeGenerator.Capabilities.Float16Native)
            {
                bool fromDouble = value.Value.BasicValueType == BasicValueType.Float64
                    && TypeGenerator.Capabilities.Extensions.Contains("cl_khr_fp64");
                statement.AppendCommand(fromDouble ? "_f64_round_half" : "_f32_round_half");
                statement.BeginArguments();
                if (!fromDouble)
                    statement.AppendCast(ArithmeticBasicValueType.Float32);
                statement.AppendCast(value.SourceType);
                statement.AppendArgument(sourceValue);
                statement.EndArguments();
                return;
            }

            // bf16 / FP8 / FP4 are always held in a float on OpenCL and were rounded only at a store to a buffer of the
            // type: float -> T -> float in registers was the identity (SpawnDev.ILGPU.ML's bf16 hi + lo split of fp16
            // biases got lo = 0; Tuvok 2026-11-14). Round through the bit pattern with the prologue helpers.
            string? encode = null, decode = null;
            switch (value.BasicValueType)
            {
                case BasicValueType.BFloat16: encode = "_f32_to_bf16_bits"; decode = "_bf16_bits_to_f32"; break;
                case BasicValueType.Float8E4M3: encode = "_f32_to_e4m3_bits"; decode = "_e4m3_bits_to_f32"; break;
                case BasicValueType.Float8E5M2: encode = "_f32_to_e5m2_bits"; decode = "_e5m2_bits_to_f32"; break;
                case BasicValueType.Float4E2M1: encode = "_f32_to_e2m1_bits"; decode = "_e2m1_bits_to_f32"; break;
            }
            if (encode is not null && value.Value.BasicValueType != value.BasicValueType)
            {
                statement.AppendCommand(decode!);
                statement.BeginArguments();
                statement.AppendCommand(encode);
                statement.BeginArguments();
                if (value.Value.BasicValueType == BasicValueType.Float64
                    && TypeGenerator.Capabilities.Extensions.Contains("cl_khr_fp64"))
                {
                    // round-to-odd, so the rounding to the narrow type is the only one (as from a double on the host)
                    statement.AppendCommand("_f64_to_f32_rto");
                    statement.BeginArguments();
                    statement.AppendArgument(sourceValue);
                    statement.EndArguments();
                }
                else
                {
                    statement.AppendCast(ArithmeticBasicValueType.Float32);
                    statement.AppendCast(value.SourceType);
                    statement.AppendArgument(sourceValue);
                }
                statement.EndArguments();
                statement.EndArguments();
                return;
            }

            // A QInt4 / QUInt4 source (held in an int) is re-extended by THIS convert's sign first: the two share the IR
            // type, and the packed load takes the sign from the kernel parameter's .NET type, which it finds only for a
            // direct view parameter. A QUInt4 view inside a struct parameter loaded sign-extended, so code 15 converted
            // to -1 / 4294967295 (5.4.61); QUInt4's int / uint / float operators are SourceUnsigned converts. (QUInt4
            // converts only to int, uint and float; a Half / bf16 / FP8 target goes through float.)
            if (value.Value.BasicValueType == BasicValueType.QInt4 && value.BasicValueType != BasicValueType.QInt4)
            {
                statement.AppendCast(value.TargetType);
                statement.AppendCast(value.SourceType);
                statement.AppendCommand(value.IsSourceUnsigned ? "(((int)" : "((((int)");
                statement.Append(sourceValue);
                statement.AppendCommand(value.IsSourceUnsigned ? ") & 0xF)" : ") << 28) >> 28)");
                return;
            }

            statement.AppendCast(value.TargetType);
            statement.AppendCast(value.SourceType);
            statement.AppendArgument(sourceValue);
        }

        /// <summary>
        /// Generates code for the given cast value.
        /// </summary>
        /// <param name="cast">The cast value to generte code for.</param>
        private void GenerateCodeForCast(CastValue cast)
        {
            var sourceValue = Load(cast.Value);

            var target = Allocate(cast);
            using var statement = BeginStatement(target);
            statement.AppendCast(cast.TargetType);
            statement.AppendArgument(sourceValue);
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(IntAsPointerCast)"/>
        public void GenerateCode(IntAsPointerCast cast) => GenerateCodeForCast(cast);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(IntAsPointerCast)"/>
        public void GenerateCode(PointerAsIntCast cast) => GenerateCodeForCast(cast);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(PointerCast)"/>
        public void GenerateCode(PointerCast value) => GenerateCodeForCast(value);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(FloatAsIntCast)"/>
        public void GenerateCode(FloatAsIntCast value)
        {
            var source = Load(value.Value);
            var target = Allocate(value);

            // EMULATED HALF: when cl_khr_fp16 is unavailable, CLTypeGenerator promotes
            // Half values to `float` for compute. The naive emit `as_short(float_value)`
            // is invalid OpenCL (size mismatch: 4 vs 2 bytes) and even if accepted gives
            // f32 IEEE-754 bits, not the 16-bit Half pattern. AscendingHalf radix-sort
            // depends on the Half bit pattern (NumBits=16, sign at bit 15), so without
            // this fix every Half radix sort silently produced wrong output.
            // Use the _f32_to_half_bits helper emitted in the kernel prologue.
            bool isEmulatedHalfSource =
                value.Value.BasicValueType == BasicValueType.Float16
                && !TypeGenerator.Capabilities.Float16Native;
            if (isEmulatedHalfSource)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_f32_to_half_bits");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            // bf16 is ALWAYS emulated as float on OpenCL (no native bf16 type). FloatAsInt(bf16)
            // must yield the 16-bit bf16 pattern, not the promoted-f32 bits - use the
            // _f32_to_bf16_bits helper emitted in the kernel prologue (same one the store path
            // uses). Drives AscendingBFloat16 radix sort (NumBits=16).
            if (value.Value.BasicValueType == BasicValueType.BFloat16)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_f32_to_bf16_bits");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            // FP8 is ALWAYS emulated as float on OpenCL. FloatAsInt(fp8) must yield the 1-byte
            // FP8 pattern, not the promoted-f32 bits - use the _f32_to_e4m3_bits/_f32_to_e5m2_bits
            // helper (same one the store path uses). Drives the AscendingFloat8E4M3/E5M2 radix
            // sort (NumBits=8).
            if (value.Value.BasicValueType == BasicValueType.Float8E4M3 ||
                value.Value.BasicValueType == BasicValueType.Float8E5M2)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand(
                    value.Value.BasicValueType == BasicValueType.Float8E4M3 ?
                    "_f32_to_e4m3_bits" : "_f32_to_e5m2_bits");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            // FP4 is ALWAYS emulated as float on OpenCL. FloatAsInt(fp4) must yield the 4-bit
            // E2M1 pattern (low nibble) via _f32_to_e2m1_bits. Drives the AscendingFloat4E2M1
            // radix sort (NumBits=4).
            if (value.Value.BasicValueType == BasicValueType.Float4E2M1)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_f32_to_e2m1_bits");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            using var statement2 = BeginStatement(target);
            statement2.AppendCommand(
                value.BasicValueType == BasicValueType.Int64 ?
                CLInstructions.DoubleAsLong :
                value.BasicValueType == BasicValueType.Int32 ?
                CLInstructions.FloatAsInt :
                CLInstructions.HalfAsShort);
            statement2.BeginArguments();
            statement2.AppendArgument(source);
            statement2.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(IntAsFloatCast)"/>
        public void GenerateCode(IntAsFloatCast value)
        {
            var source = Load(value.Value);
            var target = Allocate(value);

            // Symmetric inverse of FloatAsIntCast for emulated Half.
            bool isEmulatedHalfTarget =
                value.BasicValueType == BasicValueType.Float16
                && !TypeGenerator.Capabilities.Float16Native;
            if (isEmulatedHalfTarget)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_half_bits_to_f32");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            // Symmetric inverse for bf16 (always emulated): widen the 16-bit pattern to f32.
            // Defensive - the frontend has no IntAsFloat->BFloat16 overload today.
            if (value.BasicValueType == BasicValueType.BFloat16)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_bf16_bits_to_f32");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            // Symmetric inverse for FP8 (always emulated): widen the 1-byte pattern to f32.
            // Defensive - the frontend has no IntAsFloat->Float8 overload today.
            if (value.BasicValueType == BasicValueType.Float8E4M3 ||
                value.BasicValueType == BasicValueType.Float8E5M2)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand(
                    value.BasicValueType == BasicValueType.Float8E4M3 ?
                    "_e4m3_bits_to_f32" : "_e5m2_bits_to_f32");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            // Symmetric inverse for FP4 (always emulated): widen the 4-bit pattern to f32.
            // Defensive - the frontend has no IntAsFloat->Float4E2M1 overload today.
            if (value.BasicValueType == BasicValueType.Float4E2M1)
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_e2m1_bits_to_f32");
                statement.BeginArguments();
                statement.AppendArgument(source);
                statement.EndArguments();
                return;
            }

            using var statement2 = BeginStatement(target);
            statement2.AppendCommand(
                value.BasicValueType == BasicValueType.Float64 ?
                CLInstructions.LongAsDouble :
                value.BasicValueType == BasicValueType.Float32 ?
                CLInstructions.IntAsFloat :
                CLInstructions.ShortAsHalf);
            statement2.BeginArguments();
            statement2.AppendArgument(source);
            statement2.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(Predicate)"/>
        public void GenerateCode(Predicate predicate)
        {
            var condition = Load(predicate.Condition);
            var trueValue = Load(predicate.TrueValue);
            var falseValue = Load(predicate.FalseValue);

            var target = Allocate(predicate);
            using var statement = BeginStatement(target);
            statement.AppendArgument(condition);
            statement.AppendCommand(CLInstructions.SelectOperation1);
            statement.AppendArgument(trueValue);
            statement.AppendCommand(CLInstructions.SelectOperation2);
            statement.AppendArgument(falseValue);
        }

        /// <summary>
        /// Throws an exception if the supplied atomic operation is not supported
        /// by the capabilities of the accelerator.
        /// </summary>
        /// <param name="atomic">The atomic operation.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void ThrowIfUnsupportedAtomicOperation(AtomicValue atomic)
        {
            if ((atomic.ArithmeticBasicValueType == ArithmeticBasicValueType.Int64 ||
                atomic.ArithmeticBasicValueType == ArithmeticBasicValueType.UInt64 ||
                atomic.ArithmeticBasicValueType == ArithmeticBasicValueType.Float64) &&
                !TypeGenerator.Capabilities.Int64_Atomics)
            {
                throw CLCapabilityContext.GetNotSupportedInt64_AtomicsException();
            }
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(GenericAtomic)"/>
        public void GenerateCode(GenericAtomic atomic)
        {
            ThrowIfUnsupportedAtomicOperation(atomic);

            var target = Load(atomic.Target);
            var value = Load(atomic.Value);
            var result = Allocate(atomic);
            if (!Backend.Capabilities.GenericAtomics)
            {
                AppendNamedSpaceAtomic(atomic, atomic.Kind, result, target, value, null);
                return;
            }

            var atomicOperation = CLInstructions.GetAtomicOperation(atomic.Kind);
            using var statement = BeginStatement(result, atomicOperation);
            statement.BeginArguments();
            statement.AppendAtomicCast(atomic.ArithmeticBasicValueType);
            statement.AppendArgument(target);
            statement.AppendArgument();
            statement.AppendCast(atomic.ArithmeticBasicValueType);
            statement.Append(value);
            statement.EndArguments();
        }

        /// <summary>
        /// An atomic operation as in OpenCL 1.2. It names the address space of its pointer.
        /// </summary>
        /// <param name="atomic">The operation.</param>
        /// <param name="kind">Its kind, null for a compare and exchange.</param>
        /// <param name="result">Gets the old value.</param>
        /// <param name="target">The address.</param>
        /// <param name="first">The first operand.</param>
        /// <param name="second">The second operand (if any).</param>
        private void AppendNamedSpaceAtomic(
            AtomicValue atomic,
            AtomicKind? kind,
            Variable result,
            Variable target,
            Variable first,
            Variable? second)
        {
            var space = atomic.Target.Type.AsNotNullCast<AddressSpaceType>().AddressSpace;
            if (space == MemoryAddressSpace.Generic)
                throw CLCapabilityContext.GetNotSupportedGenericAddressSpaceException();

            var type = atomic.ArithmeticBasicValueType;
            bool is64Bit = atomic.BasicValueType == BasicValueType.Int64;
            using var statement = BeginStatement(
                result,
                CLInstructions.GetNamedSpaceAtomicOperation(kind, is64Bit));
            statement.BeginArguments();
            statement.AppendCast(
                "volatile " + CLInstructions.GetAddressSpacePrefix(space) + " " +
                TypeGenerator.GetBasicValueType(type) + CLInstructions.DereferenceOperation);
            statement.AppendArgument(target);
            statement.AppendArgumentWithCast(first, type);
            if (second is not null)
                statement.AppendArgumentWithCast(second, type);
            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(AtomicCAS)"/>
        public void GenerateCode(AtomicCAS atomicCAS)
        {
            ThrowIfUnsupportedAtomicOperation(atomicCAS);

            var target = Load(atomicCAS.Target);
            var value = Load(atomicCAS.Value);
            var compare = Load(atomicCAS.CompareValue);

            // The internal AtomicCAS value "returns" the old value that was stored
            // at the memory location. If the emitted operation fails the comparison
            // check, we will "return" the updated value stored in "targetVariable". If
            // the operation succeeds we will return the old value stored in
            // "targetVariable". Consequently, we will always assign the value stored in
            // "targetVariable" the be the "result" of the computation.
            var targetVariable = Allocate(atomicCAS);
            if (!Backend.Capabilities.GenericAtomics)
            {
                AppendNamedSpaceAtomic(
                    atomicCAS,
                    null,
                    targetVariable,
                    target,
                    value,
                    compare);
                return;
            }

            // Copy the compare value into the target variable to avoid modifications of
            // the input value
            using (var statement = BeginStatement(targetVariable))
                statement.Append(value);

            // Perform the atomic operation and ignore the resulting bool value
            using (var statement = BeginStatement(CLInstructions.AtomicCASOperation))
            {
                statement.BeginArguments();
                statement.AppendAtomicCast(atomicCAS.ArithmeticBasicValueType);
                statement.AppendArgument(target);
                statement.AppendArgumentAddressWithCast(
                    targetVariable,
                    atomicCAS.ArithmeticBasicValueType);
                statement.AppendArgumentWithCast(
                    compare,
                    atomicCAS.ArithmeticBasicValueType);
                statement.EndArguments();
            }
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(Alloca)"/>
        public void GenerateCode(Alloca alloca)
        {
            // Ignore alloca
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(MemoryBarrier)"/>
        public void GenerateCode(MemoryBarrier barrier)
        {
            // Local memory too: see GenerateCode(Barrier).
            var fenceFlags = CLInstructions.GetMemoryFenceFlags(true) + " | " + CLInstructions.GetMemoryFenceFlags(false);
            if (!Backend.Capabilities.GenericAtomics)
            {
                using var fence = BeginStatement("mem_fence");
                fence.BeginArguments();
                fence.AppendCommand(fenceFlags);
                fence.EndArguments();
                return;
            }
            var command = CLInstructions.GetMemoryBarrier(
                barrier.Kind,
                out string memoryScope);
            using var statement = BeginStatement(command);
            statement.BeginArguments();

            statement.AppendArgument();
            statement.AppendCommand(fenceFlags);

            statement.AppendArgument();
            statement.AppendCommand("memory_order_seq_cst");

            statement.AppendArgument();
            statement.AppendCommand(memoryScope);

            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(Load)"/>
        public void GenerateCode(Load load)
        {
            var address = Load(load.Source);
            var target = Allocate(load);

            // Float16 emulation: use vload_half(index, basePtr) for correct 2-byte stride
            if (_f16EmulatedLEAs.TryGetValue(address.ToString(), out var f16Lea))
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand($"vload_half(");
                statement.AppendArgument(f16Lea.Index);
                statement.AppendCommand(", " + HalfPointerCast(load.Source.Type));
                statement.AppendArgument(f16Lea.BasePtr);
                statement.AppendCommand(")");
                return;
            }

            // Float16 emulation fallback: address is a direct base pointer to half[]
            // (no LEA computed - e.g. output[0] optimized to direct base ptr). Use
            // vload_half(0, basePtr) since dereferencing as float* would read 4 bytes
            // from a 2-byte half slot at wrong stride.
            if (IsFloat16PointerEmulated(load.Source.Type))
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("vload_half(0, " + HalfPointerCast(load.Source.Type));
                statement.AppendArgument(address);
                statement.AppendCommand(")");
                return;
            }

            // BFloat16 emulation: read the raw ushort and convert to f32 via shift helper.
            if (_bf16EmulatedLEAs.TryGetValue(address.ToString(), out var bf16Lea))
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_bf16_bits_to_f32(");
                statement.AppendArgument(bf16Lea.BasePtr);
                statement.AppendIndexer(bf16Lea.Index);
                statement.AppendCommand(")");
                return;
            }
            if (IsBFloat16PointerEmulated(load.Source.Type))
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_bf16_bits_to_f32(");
                statement.AppendCommand(CLInstructions.DereferenceOperation);
                statement.AppendArgument(address);
                statement.AppendCommand(")");
                return;
            }

            // FP8 emulation: read the raw uchar and convert to f32 via the format's helper.
            if (_fp8EmulatedLEAs.TryGetValue(address.ToString(), out var fp8Lea))
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand(fp8Lea.IsE4M3 ? "_e4m3_bits_to_f32(" : "_e5m2_bits_to_f32(");
                statement.AppendArgument(fp8Lea.BasePtr);
                statement.AppendIndexer(fp8Lea.Index);
                statement.AppendCommand(")");
                return;
            }
            if (IsFloat8PointerEmulated(load.Source.Type, out bool loadIsE4M3))
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand(loadIsE4M3 ? "_e4m3_bits_to_f32(" : "_e5m2_bits_to_f32(");
                statement.AppendCommand(CLInstructions.DereferenceOperation);
                statement.AppendArgument(address);
                statement.AppendCommand(")");
                return;
            }

            // FP4 PACKED emulation: read the byte at (index>>1), extract the (index&1) nibble, and decode
            // the 4-bit E2M1 code to f32. Same nibble addressing as the QInt4 load below; only the
            // at-nibble transform differs (E2M1 decode vs int sign/zero-extend).
            if (_fp4EmulatedLEAs.TryGetValue(address.ToString(), out var fp4Lea))
            {
                string b = fp4Lea.BasePtr.ToString();
                string i = fp4Lea.Index.ToString();
                string nib = $"(({b}[({i}) >> 1] >> ((({i}) & 1) << 2)) & 0xF)";
                using var statement = BeginStatement(target);
                statement.AppendCommand($"_e2m1_bits_to_f32({nib})");
                return;
            }

            // Int4 PACKED emulation: read the byte at (index>>1), extract the (index&1) nibble, and
            // sign-extend to i32 inline ( (nib ^ 0x8) - 0x8 ). No address-space-qualified helper:
            // the nibble math is emitted directly over the base-ptr + index variables.
            if (_qint4EmulatedLEAs.TryGetValue(address.ToString(), out var int4Lea))
            {
                string b = int4Lea.BasePtr.ToString();
                string i = int4Lea.Index.ToString();
                string nib = $"(({b}[({i}) >> 1] >> ((({i}) & 1) << 2)) & 0xF)";
                string expr = int4Lea.IsSigned ? $"((((int){nib}) ^ 0x8) - 0x8)" : $"((int){nib})";
                using var statement = BeginStatement(target);
                statement.AppendCommand(expr);
                return;
            }
            if (IsFloat4PointerEmulated(load.Source.Type))
            {
                using var statement = BeginStatement(target);
                statement.AppendCommand("_e2m1_bits_to_f32(");
                statement.AppendCommand(CLInstructions.DereferenceOperation);
                statement.AppendArgument(address);
                statement.AppendCommand(")");
                return;
            }

            // A global or shared structure of four (two) 32-bit fields at an address aligned to its size: one float4 / int4
            // (float2 / int2) load, unpacked into the fields (the PTX backend's ld.v4 / ld.v2 from the same analysis).
            if (TryGetVectorAccess(load.Source, load.Type, out string? loadSpace, out string? loadVector, out int loadCount))
            {
                Declare(target);
                for (int i = 0; i < loadCount; ++i)
                {
                    using var statement = BeginStatement(target, new FieldAccess(i));
                    statement.AppendCommand("(*(" + loadSpace + " " + loadVector + "*)");
                    statement.Append(address);
                    statement.AppendCommand(")." + VectorComponents[i]);
                }
                return;
            }

            using var statement2 = BeginStatement(target);
            statement2.AppendCommand(CLInstructions.DereferenceOperation);
            statement2.AppendArgument(address);
        }

        // vector components in field order
        private static readonly string[] VectorComponents = { "x", "y", "z", "w" };

        /// <summary>
        /// True when an access of <paramref name="valueType"/> through <paramref name="pointer"/> can be one vector access: a
        /// global or shared pointer, a structure of two or four fields of one 32-bit type (float or int, no padding), and an
        /// address the pointer alignment analysis proves aligned to the structure's size. Never decided by the type alone: an
        /// unaligned vector access is undefined in OpenCL C (and faults on some devices). Shared arrays are declared with the
        /// alignment the analysis assigns them (DeclareAllocation); dynamic shared memory is a kernel argument whose
        /// alignment is not declared here, so a kernel with it keeps scalar shared accesses. <paramref name="addressSpace"/>
        /// is the pointer's address space qualifier (<c>global</c>, <c>local</c>), <paramref name="vectorType"/> the vector
        /// type (<c>float4</c>, <c>int2</c>, ...).
        /// </summary>
        private bool TryGetVectorAccess(Value pointer, TypeNode valueType, out string? addressSpace, out string? vectorType, out int count)
        {
            addressSpace = null;
            vectorType = null;
            count = 0;
            if (PointerAlignments.IsEmpty ||
                pointer.Type is not AddressSpaceType pointerType ||
                !(pointerType.AddressSpace == MemoryAddressSpace.Global ||
                  pointerType.AddressSpace == MemoryAddressSpace.Shared && !HasDynamicSharedMemory) ||
                valueType is not StructureType structureType)
                return false;
            int n = structureType.NumFields;
            if (n != 2 && n != 4 || structureType.Size != n * 4)
                return false;
            var basic = structureType.Fields[0].BasicValueType;
            if (basic != BasicValueType.Float32 && basic != BasicValueType.Int32)
                return false;
            for (int i = 1; i < n; ++i)
            {
                if (structureType.Fields[i].BasicValueType != basic)
                    return false;
            }
            int alignment = PointerAlignments.GetAlignment(pointer, pointerType.ElementType.Alignment);
            if (alignment < n * 4)
                return false;
            addressSpace = CLInstructions.GetAddressSpacePrefix(pointerType.AddressSpace);
            vectorType = (basic == BasicValueType.Float32 ? "float" : "int") + n;
            count = n;
            return true;
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(Store)"/>
        public void GenerateCode(Store store)
        {
            var address = Load(store.Target);
            var value = Load(store.Value);

            // Float16 emulation: use vstore_half(value, index, basePtr)
            if (_f16EmulatedLEAs.TryGetValue(address.ToString(), out var f16StoreLea))
            {
                using var statement = BeginStatement("vstore_half(");
                statement.AppendArgument(value);
                statement.AppendCommand(", ");
                statement.AppendArgument(f16StoreLea.Index);
                statement.AppendCommand(", " + HalfPointerCast(store.Target.Type));
                statement.AppendArgument(f16StoreLea.BasePtr);
                statement.AppendCommand(")");
                return;
            }

            // Float16 emulation fallback: target is a direct base pointer to half[]
            // (no LEA computed - e.g. output[0] optimized to direct base ptr). Use
            // vstore_half(value, 0, basePtr) since `*ptr = float_val` would write
            // 4 bytes into a 2-byte half slot, leaving the half value as 0.
            if (IsFloat16PointerEmulated(store.Target.Type))
            {
                using var statement = BeginStatement("vstore_half(");
                statement.AppendArgument(value);
                statement.AppendCommand(", 0, " + HalfPointerCast(store.Target.Type));
                statement.AppendArgument(address);
                statement.AppendCommand(")");
                return;
            }

            // BFloat16 emulation: convert f32 -> bf16 bits (RNE) and store as raw ushort.
            if (_bf16EmulatedLEAs.TryGetValue(address.ToString(), out var bf16StoreLea))
            {
                using var statement = BeginStatement(bf16StoreLea.BasePtr, bf16StoreLea.Index);
                statement.AppendCommand("_f32_to_bf16_bits(");
                statement.AppendArgument(value);
                statement.AppendCommand(")");
                return;
            }
            if (IsBFloat16PointerEmulated(store.Target.Type))
            {
                using var statement = BeginStatement(CLInstructions.DereferenceOperation);
                statement.AppendArgument(address);
                statement.AppendCommand(CLInstructions.AssignmentOperation);
                statement.AppendCommand("_f32_to_bf16_bits(");
                statement.AppendArgument(value);
                statement.AppendCommand(")");
                return;
            }

            // FP8 emulation: convert f32 -> fp8 bits (RNE) and store as raw uchar.
            if (_fp8EmulatedLEAs.TryGetValue(address.ToString(), out var fp8StoreLea))
            {
                using var statement = BeginStatement(fp8StoreLea.BasePtr, fp8StoreLea.Index);
                statement.AppendCommand(fp8StoreLea.IsE4M3 ? "_f32_to_e4m3_bits(" : "_f32_to_e5m2_bits(");
                statement.AppendArgument(value);
                statement.AppendCommand(")");
                return;
            }
            if (IsFloat8PointerEmulated(store.Target.Type, out bool storeIsE4M3))
            {
                using var statement = BeginStatement(CLInstructions.DereferenceOperation);
                statement.AppendArgument(address);
                statement.AppendCommand(CLInstructions.AssignmentOperation);
                statement.AppendCommand(storeIsE4M3 ? "_f32_to_e4m3_bits(" : "_f32_to_e5m2_bits(");
                statement.AppendArgument(value);
                statement.AppendCommand(")");
                return;
            }

            // FP4 PACKED emulation: round f32 -> e2m1 nibble (RNE) and write ONLY that nibble of byte
            // (index>>1) via the SAME atomic word RMW helper the QInt4 store uses (adjacent threads write
            // the two nibbles of one byte). The helper writes the low 4 bits of its value arg, so pass
            // the encoded E2M1 code.
            if (_fp4EmulatedLEAs.TryGetValue(address.ToString(), out var fp4StoreLea))
            {
                using var statement = BeginStatement("_qint4_store(");
                statement.AppendArgument(fp4StoreLea.BasePtr);
                statement.AppendCommand(", ");
                statement.AppendArgument(fp4StoreLea.Index);
                statement.AppendCommand(", _f32_to_e2m1_bits(");
                statement.AppendArgument(value);
                statement.AppendCommand("))");
                return;
            }
            if (IsFloat4PointerEmulated(store.Target.Type))
            {
                using var statement = BeginStatement(CLInstructions.DereferenceOperation);
                statement.AppendArgument(address);
                statement.AppendCommand(CLInstructions.AssignmentOperation);
                statement.AppendCommand("_f32_to_e2m1_bits(");
                statement.AppendArgument(value);
                statement.AppendCommand(")");
                return;
            }

            // Int4 PACKED emulation: write the (index&1) nibble of byte (index>>1) via the atomic
            // word RMW helper (adjacent threads write the two nibbles of one byte concurrently). The
            // value's low 4 bits are the stored nibble; signedness is irrelevant on store.
            if (_qint4EmulatedLEAs.TryGetValue(address.ToString(), out var int4StoreLea))
            {
                using var statement = BeginStatement("_qint4_store(");
                statement.AppendArgument(int4StoreLea.BasePtr);
                statement.AppendCommand(", ");
                statement.AppendArgument(int4StoreLea.Index);
                statement.AppendCommand(", ");
                statement.AppendArgument(value);
                statement.AppendCommand(")");
                return;
            }

            // the store counterpart of the vector load: one float4 / int4 (float2 / int2) store built from the fields
            if (TryGetVectorAccess(store.Target, store.Value.Type, out string? storeSpace, out string? storeVector, out int storeCount))
            {
                using var statement = BeginStatement(CLInstructions.DereferenceOperation);
                statement.AppendCommand("(" + storeSpace + " " + storeVector + "*)");
                statement.Append(address);
                statement.AppendCommand(CLInstructions.AssignmentOperation);
                statement.AppendCommand("(" + storeVector + ")(");
                for (int i = 0; i < storeCount; ++i)
                {
                    if (i > 0)
                        statement.AppendCommand(",");
                    statement.Append(value);
                    statement.AppendField(new FieldAccess(i));
                }
                statement.AppendCommand(")");
                return;
            }

            using var statement2 = BeginStatement(CLInstructions.DereferenceOperation);
            statement2.AppendArgument(address);
            statement2.AppendCommand(CLInstructions.AssignmentOperation);
            statement2.AppendArgument(value);
        }

        // vload_half / vstore_half take a half pointer and are overloaded per address space. The emulated Half element
        // pointer is a float pointer: generic, it converts to one overload; once O2 has inferred its address space
        // (`global float*`), it converts to the generic and the global overload alike ("call to 'vload_half' is
        // ambiguous", CL_BUILD_PROGRAM_FAILURE). A cast to a half pointer in the pointer's own address space matches
        // one overload at every optimization level.
        private static string HalfPointerCast(TypeNode pointerType) =>
            pointerType is PointerType ptr
                ? $"({CLInstructions.GetAddressSpacePrefix(ptr.AddressSpace)} half*)"
                : string.Empty;

        private bool IsFloat16PointerEmulated(TypeNode type) =>
            type is PointerType ptr
            && ptr.ElementType is PrimitiveType pe
            && pe.BasicValueType == BasicValueType.Float16
            && !TypeGenerator.Capabilities.Float16Native;

        private static bool IsBFloat16PointerEmulated(TypeNode type) =>
            type is PointerType ptr
            && ptr.ElementType is PrimitiveType pe
            && pe.BasicValueType == BasicValueType.BFloat16;

        private static bool IsFloat8PointerEmulated(TypeNode type, out bool isE4M3)
        {
            isE4M3 = false;
            if (type is PointerType ptr
                && ptr.ElementType is PrimitiveType pe
                && (pe.BasicValueType == BasicValueType.Float8E4M3
                    || pe.BasicValueType == BasicValueType.Float8E5M2))
            {
                isE4M3 = pe.BasicValueType == BasicValueType.Float8E4M3;
                return true;
            }
            return false;
        }

        private static bool IsFloat4PointerEmulated(TypeNode type) =>
            type is PointerType ptr
            && ptr.ElementType is PrimitiveType pe
            && pe.BasicValueType == BasicValueType.Float4E2M1;

        /// <summary cref="IBackendCodeGenerator.GenerateCode(LoadFieldAddress)"/>
        public void GenerateCode(LoadFieldAddress value)
        {
            var source = Load(value.Source);
            var target = Allocate(value);

            using var statement = BeginStatement(target);
            // an emulated Half is a float pointer here, its field a ushort; the fields of
            // an inner structure lie directly in the outer one, so the address of the
            // first one has another type (an error in Intel's compiler)
            if (IsFloat16PointerEmulated(value.Type) || value.FieldSpan.HasSpan)
                statement.AppendCast(value.Type);
            statement.AppendCommand(CLInstructions.AddressOfOperation);
            statement.AppendArgument(source);
            statement.AppendFieldViaPtr(value.FieldSpan.Access);
        }

        /// <summary>
        /// The helpers between the float a small floating-point value computes as and the 1 or
        /// 2 bytes it has as a field of a structure (CLTypeGenerator.GetFieldStorageType).
        /// False for every type a field stores as it is.
        /// </summary>
        private bool TryGetSubWordFloatHelpers(
            TypeNode fieldType,
            out string encode,
            out string decode)
        {
            (encode, decode) = !(fieldType is PrimitiveType primitiveType)
                ? (string.Empty, string.Empty)
                : primitiveType.BasicValueType switch
                {
                    BasicValueType.Float16 when !TypeGenerator.Capabilities.Float16Native =>
                        ("_f32_to_half_bits(", "_half_bits_to_f32("),
                    BasicValueType.BFloat16 => ("_f32_to_bf16_bits(", "_bf16_bits_to_f32("),
                    BasicValueType.Float8E4M3 => ("_f32_to_e4m3_bits(", "_e4m3_bits_to_f32("),
                    BasicValueType.Float8E5M2 => ("_f32_to_e5m2_bits(", "_e5m2_bits_to_f32("),
                    BasicValueType.Float4E2M1 => ("_f32_to_e2m1_bits(", "_e2m1_bits_to_f32("),
                    _ => (string.Empty, string.Empty),
                };
            return encode.Length > 0;
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(AlignTo)"/>
        public void GenerateCode(AlignTo value)
        {
            // Load the base view pointer
            var source = Load(value.Source);
            var target = Allocate(value);
            var alignmentVariable = Load(value.AlignmentInBytes);
            var arithmeticBasicValueType =
                value.Source.BasicValueType.GetArithmeticBasicValueType(true);

            // var baseOffset = (int)ptr & (alignmentInBytes - 1);
            var baseOffset = AllocateType(arithmeticBasicValueType);
            using (var statement = BeginStatement(baseOffset))
            {
                statement.AppendCast(arithmeticBasicValueType);
                statement.AppendArgument(source);
                statement.AppendCommand(CLInstructions.GetArithmeticOperation(
                    BinaryArithmeticKind.And,
                    isFloat: false,
                    out bool _));
                // Optimize for the case in which the alignment is a constant value
                if (value.TryGetAlignmentConstant(out int alignment))
                {
                    statement.AppendConstant(alignment - 1);
                }
                else
                {
                    statement.AppendCommand('(');
                    statement.AppendArgument(alignmentVariable);
                    statement.AppendCommand(CLInstructions.GetArithmeticOperation(
                        BinaryArithmeticKind.Sub,
                        isFloat: false,
                        out bool _));
                    statement.AppendConstant(1);
                    statement.AppendCommand(')');
                }
            }

            // if (baseOffset == 0) { 0 } else { alignment - baseOffset }
            var adjustment = AllocateType(arithmeticBasicValueType);
            using (var selectStatement = BeginStatement(adjustment))
            {
                selectStatement.AppendArgument(baseOffset);
                selectStatement.AppendCommand(" == 0 ? 0 : (");
                if (value.TryGetAlignmentConstant(out int alignmentConstant))
                    selectStatement.AppendConstant(alignmentConstant);
                else
                    selectStatement.AppendArgument(alignmentVariable);
                selectStatement.AppendCommand(CLInstructions.GetArithmeticOperation(
                    BinaryArithmeticKind.Sub,
                    isFloat: false,
                    out bool _));
                selectStatement.AppendArgument(baseOffset);
                selectStatement.AppendCommand(')');
            }

            // Adjust the given pointer
            using var command = BeginStatement(target);
            command.AppendCast(value.Type);
            command.AppendCommand('(');
            command.AppendCast(arithmeticBasicValueType);
            command.AppendArgument(source);
            command.AppendCommand(CLInstructions.GetArithmeticOperation(
                BinaryArithmeticKind.Add,
                isFloat: false,
                out bool _));
            command.AppendArgument(adjustment);
            command.AppendCommand(')');
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(AsAligned)"/>
        public void GenerateCode(AsAligned value)
        {
            var source = Load(value.Source);
            Bind(value, source);
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(PrimitiveValue)"/>
        public void GenerateCode(PrimitiveValue value) =>
            Allocate(value);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(StringValue)"/>
        public void GenerateCode(StringValue value)
        {
            var target = Allocate(value);
            using var statement = BeginStatement(target);
            statement.AppendConstant(value.String);
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(NullValue)"/>
        public void GenerateCode(NullValue value)
        {
            if (value.Type.IsVoidType)
                return;
            var target = Allocate(value);
            if (value.Type is StructureType structureType)
            {
                Declare(target);
                for (int i = 0, e = structureType.NumFields; i < e; ++i)
                {
                    using var statement = BeginStatement(target, i);
                    statement.AppendCast(structureType[i]);
                    statement.AppendConstant(0);
                }
            }
            else
            {
                using var statement = BeginStatement(target);
                statement.AppendCast(value.Type);
                statement.AppendConstant(0);
            }
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(StructureValue)"/>
        public void GenerateCode(StructureValue value)
        {
            var target = Allocate(value);
            Declare(target);
            for (int i = 0, e = value.Count; i < e; ++i)
            {
                using var statement = BeginStatement(target, i);
                bool convert = TryGetSubWordFloatHelpers(
                    value[i].Type,
                    out var encode,
                    out _);
                if (convert)
                    statement.AppendCommand(encode);
                statement.AppendArgument(Load(value[i]));
                if (convert)
                    statement.AppendCommand(")");
            }
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(GetField)"/>
        public void GenerateCode(GetField value)
        {
            var source = Load(value.ObjectValue);
            var target = Allocate(value);

            var span = value.FieldSpan;
            if (!span.HasSpan)
            {
                // Extract primitive value from the given target
                using var statement = BeginStatement(target);
                bool convert = TryGetSubWordFloatHelpers(value.Type, out _, out var decode);
                if (convert)
                    statement.AppendCommand(decode);
                statement.AppendArgument(source);
                statement.AppendField(span.Access);
                if (convert)
                    statement.AppendCommand(")");
            }
            else
            {
                // Result is a structure type
                Declare(target);
                for (int i = 0; i < span.Span; ++i)
                {
                    using var statement = BeginStatement(target, i);
                    statement.AppendArgument(source);
                    statement.AppendField(span.Access.Add(i));
                }
            }
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(SetField)"/>
        public void GenerateCode(SetField value)
        {
            var source = Load(value.ObjectValue);
            var set = Load(value.Value);
            var target = Allocate(value);

            // Copy value
            using (var statement = BeginStatement(target))
                statement.AppendArgument(source);

            var span = value.FieldSpan;
            if (!span.HasSpan)
            {
                // Update field value
                using var statement = BeginStatement(target, span.Access);
                bool convert = TryGetSubWordFloatHelpers(
                    value.Value.Type,
                    out var encode,
                    out _);
                if (convert)
                    statement.AppendCommand(encode);
                statement.AppendArgument(set);
                if (convert)
                    statement.AppendCommand(")");
            }
            else
            {
                // Update field values
                for (int i = 0; i < span.Span; ++i)
                {
                    var targetAccess = span.Access.Add(i);
                    using var statement = BeginStatement(target, targetAccess);
                    statement.AppendArgument(set);
                    statement.AppendField(new FieldAccess(i));
                }
            }
        }

        private void MakeIntrinsicValue(
            Value value,
            string operation,
            string? args = null)
        {
            var target = Allocate(value);
            using var statement = BeginStatement(target);
            statement.AppendCommand(operation);
            if (args != null)
            {
                statement.BeginArguments();
                statement.AppendCommand(args);
                statement.EndArguments();
            }
        }

        private void MakeIntrinsicValue(
            Value value,
            string operation,
            DeviceConstantDimension3D dimension) =>
            MakeIntrinsicValue(
                value,
                operation,
                ((int)dimension).ToString());

        /// <summary cref="IBackendCodeGenerator.GenerateCode(GridIndexValue)"/>
        public void GenerateCode(GridIndexValue value) =>
            MakeIntrinsicValue(
                value,
                CLInstructions.GetGridIndex,
                value.Dimension);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(GroupIndexValue)"/>
        public void GenerateCode(GroupIndexValue value) =>
            MakeIntrinsicValue(
                value,
                CLInstructions.GetGroupIndex,
                value.Dimension);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(GridDimensionValue)"/>
        public void GenerateCode(GridDimensionValue value) =>
            MakeIntrinsicValue(
                value,
                CLInstructions.GetGridSize,
                value.Dimension);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(GroupDimensionValue)"/>
        public void GenerateCode(GroupDimensionValue value) =>
            MakeIntrinsicValue(
                value,
                CLInstructions.GetGroupSize,
                value.Dimension);

        /// <summary>
        /// True if a warp is a single thread: the device has no sub-groups (NVIDIA's
        /// driver). See <see cref="CLAccelerator.NoSubGroupsSwitch"/>.
        /// </summary>
        private bool WarpsOfOneThread => !Backend.Capabilities.SubGroups;

        /// <summary cref="IBackendCodeGenerator.GenerateCode(WarpSizeValue)"/>
        public void GenerateCode(WarpSizeValue value) =>
            MakeIntrinsicValue(
                value,
                WarpsOfOneThread ? "1" : CLInstructions.GetWarpSize);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(LaneIdxValue)"/>
        public void GenerateCode(LaneIdxValue value) =>
            MakeIntrinsicValue(
                value,
                WarpsOfOneThread ? "0" : CLInstructions.GetLaneIndexOperation);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(DynamicMemoryLengthValue)"/>
        public void GenerateCode(DynamicMemoryLengthValue value)
        {
            if (value.AddressSpace != MemoryAddressSpace.Shared)
                throw new InvalidCodeGenerationException();

            // Resolve the name of the variable containing the length of the
            // shared dynamic memory buffer.
            var dynamicView = value.GetFirstUseNode().ResolveAs<Alloca>().AsNotNull();
            var lengthVariableName = GetSharedMemoryAllocationLengthName(dynamicView);

            // Load the dynamic memory size (in bytes) from the dynamic length variable
            // and divide by the size in bytes of the array element.
            var target = Allocate(value);
            using var statement = BeginStatement(target);
            statement.AppendCast(value.Type);
            var operation = CLInstructions.GetArithmeticOperation(
                BinaryArithmeticKind.Div,
                value.BasicValueType.IsFloat(),
                out bool isFunction);
            if (isFunction)
            {
                statement.AppendCommand(operation);
                statement.BeginArguments();
            }
            else
            {
                statement.OpenParen();
            }

            statement.AppendCast(dynamicView.ArrayLength.Type);
            statement.AppendCommand(lengthVariableName);

            if (!isFunction)
                statement.AppendCommand(operation);

            statement.AppendArgument();
            statement.AppendConstant(value.ElementType.Size);

            if (isFunction)
                statement.EndArguments();
            else
                statement.CloseParen();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(PredicateBarrier)"/>
        public void GenerateCode(PredicateBarrier barrier)
        {
            var sourcePredicate = Load(barrier.Predicate);
            var target = Allocate(barrier);

            if (!CLInstructions.TryGetPredicateBarrier(
                barrier.Kind,
                out string? operation))
            {
                throw new InvalidCodeGenerationException();
            }

            using var statement = BeginStatement(target);
            statement.AppendCast(BasicValueType.Int1);
            statement.AppendCommand(operation);
            statement.BeginArguments();
            statement.AppendCast(BasicValueType.Int32);
            statement.AppendArgument(sourcePredicate);
            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(Barrier)"/>
        public void GenerateCode(Barrier barrier)
        {
            // A group barrier orders shared (local) memory as well as global memory. OpenCL fences only the address
            // spaces named in the flags, and the global flag alone does not order local memory (upstream ILGPU passed
            // only CLK_GLOBAL_MEM_FENCE; NVIDIA fences everything anyway, a stricter driver need not).
            if (barrier.Kind == BarrierKind.WarpLevel && WarpsOfOneThread)
                return;
            using var statement = BeginStatement(
                CLInstructions.GetBarrier(barrier.Kind));
            statement.BeginArguments();
            statement.AppendCommand(
                CLInstructions.GetMemoryFenceFlags(true) + " | " + CLInstructions.GetMemoryFenceFlags(false));
            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(Broadcast)"/>
        public void GenerateCode(Broadcast broadcast)
        {
            var source = Load(broadcast.Variable);
            var origin = Load(broadcast.Origin);
            var target = Allocate(broadcast);
            if (broadcast.Kind == BroadcastKind.WarpLevel && WarpsOfOneThread)
            {
                using var ofOne = BeginStatement(target);
                ofOne.Append(source);
                return;
            }

            using var statement = BeginStatement(target);
            statement.AppendCommand(
                CLInstructions.GetBroadcastOperation(
                broadcast.Kind));
            statement.BeginArguments();
            statement.AppendArgument(source);
            if (broadcast.Kind == BroadcastKind.GroupLevel)
            {
                // Kernels are launched with three work dimensions, so the source work-item is named by its three
                // local ids. A single argument is the overload for one dimension: right for groups with X only.
                foreach (var localId in new[]
                {
                    "% get_local_size(0)",
                    "/ get_local_size(0) % get_local_size(1)",
                    "/ (get_local_size(0) * get_local_size(1))"
                })
                {
                    statement.AppendArgument();
                    statement.AppendCommand("(size_t)");
                    statement.Append(origin);
                    statement.AppendCommand(localId);
                }
            }
            else
            {
                statement.AppendArgument(origin);
            }
            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(WarpShuffle)"/>
        public void GenerateCode(WarpShuffle shuffle)
        {
            if (WarpsOfOneThread)
            {
                var own = Load(shuffle.Variable);
                using var ofOne = BeginStatement(Allocate(shuffle));
                ofOne.Append(own);
                return;
            }
            if (!Backend.Capabilities.SubGroupShuffle)
            {
                throw new InvalidCodeGenerationException(
                    "Subgroup shuffle requires SubGroupShuffle capability (cl_intel_subgroups or cl_khr_subgroup_shuffle)");
            }

            if (!CLInstructions.TryGetShuffleOperation(
                Backend.Vendor,
                shuffle.Kind,
                Backend.Capabilities.SubGroupShuffle,
                out string? operation))
            {
                throw new InvalidCodeGenerationException();
            }

            var source = Load(shuffle.Variable);
            var origin = Load(shuffle.Origin);
            var target = Allocate(shuffle);

            using var statement = BeginStatement(target);
            statement.AppendCommand(operation);
            statement.BeginArguments();

            statement.AppendArgument(source);
            // Intel intel_sub_group_shuffle_down/up take (current, next, delta); Khronos sub_group_shuffle_down/up take (value, delta)
            bool useIntelApi = Backend.Vendor == CLDeviceVendor.Intel;
            if (useIntelApi && (shuffle.Kind == ShuffleKind.Down || shuffle.Kind == ShuffleKind.Up))
            {
                statement.AppendArgument(source); // Intel "next" param
            }
            statement.AppendArgument(origin);

            statement.EndArguments();
        }

        /// <summary cref="IBackendCodeGenerator.GenerateCode(SubWarpShuffle)"/>
        public void GenerateCode(SubWarpShuffle shuffle) =>
            throw new InvalidCodeGenerationException();

        /// <summary cref="IBackendCodeGenerator.GenerateCode(DebugAssertOperation)"/>
        public void GenerateCode(DebugAssertOperation debug) =>
            // Invalid debug node -> should have been removed
            debug.Assert(false);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(WriteToOutput)"/>
        public void GenerateCode(WriteToOutput writeToOutput) =>
            // Invalid write node -> should have been removed
            writeToOutput.Assert(false);

        /// <summary cref="IBackendCodeGenerator.GenerateCode(LanguageEmitValue)"/>
        /// <remarks>
        /// Inline PTX cannot run on OpenCL. It used to be skipped, so the kernel ran
        /// without the instruction and returned wrong values; a block behind
        /// <c>if (CudaAsm.IsSupported)</c> never gets here (the accelerator specializer
        /// folds the condition and the branch is removed).
        /// </remarks>
        public void GenerateCode(LanguageEmitValue value) =>
            throw new NotSupportedException(
                LanguageEmitValue.InlinePtxNotSupportedMessage("OpenCL"));
    }
}
