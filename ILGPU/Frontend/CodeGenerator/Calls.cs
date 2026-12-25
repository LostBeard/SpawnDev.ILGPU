// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: Calls.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Frontend.Intrinsic;
using ILGPU.IR;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Diagnostics.CodeAnalysis;
using ValueList = ILGPU.Util.InlineList<ILGPU.IR.Values.ValueReference>;

namespace ILGPU.Frontend
{
    partial class CodeGenerator
    {
        /// <summary>
        /// Creates a call instruction to the given method with the given arguments.
        /// </summary>
        /// <param name="method">The target method to invoke.</param>
        /// <param name="arguments">The call arguments.</param>
        private void CreateCall(
            MethodBase method,
            ref ValueList arguments)
        {
            var intrinsicContext = new InvocationContext(
                this,
                CompilationStackLocation.Append(Location),
                Block,
                Method,
                method,
                ref arguments);

            // Check for internal remappings first
            RemappedIntrinsics.RemapIntrinsic(ref intrinsicContext);

            // Early rejection for runtime-dependent methods
            VerifyNotRuntimeMethod(intrinsicContext.Method);

            // Handle device functions
            if (!Intrinsics.HandleIntrinsic(ref intrinsicContext, out var result))
            {
                // A function of .NET that calls itself is one that the JIT compiler
                // replaces by an instruction: here it would never end
                if (Method == intrinsicContext.Method &&
                    intrinsicContext.Method.DeclaringType?.Assembly ==
                    typeof(object).Assembly)
                {
                    throw Location.GetNotSupportedException(
                        ErrorMessages.NotSupportedRuntimeMethod,
                        intrinsicContext.Method.Name);
                }

                var targetFunction = DeclareMethod(intrinsicContext.Method);

                result = Builder.CreateCall(
                    Location,
                    targetFunction,
                    ref arguments);
            }

            // Setup result
            if (result.IsValid && !result.Type.IsVoidType)
            {
                var flags = method.GetReturnType().IsUnsignedInt()
                    ? ConvertFlags.SourceUnsigned
                    : ConvertFlags.None;
                Block.Push(LoadOntoEvaluationStack(result, flags));
            }
        }

        /// <summary>
        /// Realizes a call instruction.
        /// </summary>
        /// <param name="instruction">The instruction to realize.</param>
        private void MakeCall(ILInstruction instruction)
        {
            var method = instruction.GetArgumentAs<MethodBase>();
            if (instruction.HasFlags(ILInstructionFlags.Constrained)
                && method is MethodInfo methodInfo)
            {
                var constrainedType = instruction.FlagsContext.Argument as Type;
                method = ResolveVirtualCallTarget(methodInfo, constrainedType);
            }
            MakeCall(method);
        }

        /// <summary>
        /// Realizes a call instruction.
        /// </summary>
        /// <param name="target">The target method to invoke.</param>
        private void MakeCall(MethodBase target)
        {
            if (target == null)
                throw Location.GetInvalidOperationException();
            if (IsComparer(target) && target.IsStatic && target.Name == "get_Default")
            {
                // The comparer itself is never used: see MakeComparerCall
                Block.Push(Builder.CreatePrimitiveValue(Location, 0));
                return;
            }
            if (IsThrowHelper(target))
            {
                for (int i = target.GetParameters().Length; i > 0; --i)
                    Block.Pop();
                // ThrowIfNegative(x) only may throw: that is not known here
                MethodBuilder.Method.AddFlags(MethodFlags.MayThrow);
                if (!target.Name.StartsWith("ThrowIf", StringComparison.Ordinal))
                    MakeFailedAssertion(target.Name);
                return;
            }
            if (target.DeclaringType == typeof(Enum) &&
                target.Name == nameof(Enum.HasFlag))
            {
                MakeHasFlag();
                return;
            }
            var values = Block.PopMethodArgs(Location, target, null);
            CreateCall(target, ref values);
        }

        /// <summary>
        /// Resolves the virtual call target of the given virtual (or abstract) method.
        /// </summary>
        /// <param name="target">The virtual method to call.</param>
        /// <param name="constrainedType">
        /// The constrained type of the virtual call.
        /// </param>
        /// <returns>The resolved call target.</returns>
        [UnconditionalSuppressMessage("Trimming", "IL2060",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        [UnconditionalSuppressMessage("Trimming", "IL2070",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        [UnconditionalSuppressMessage("Trimming", "IL2072",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        private MethodInfo ResolveVirtualCallTarget(
            MethodInfo target,
            Type? constrainedType)
        {
            const BindingFlags ConstraintMethodFlags = BindingFlags.Instance |
                BindingFlags.Public | BindingFlags.NonPublic;

            if (!target.IsVirtual)
                return target;
            if (constrainedType == null)
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedVirtualMethodCallToUnconstrainedInstance,
                    target.Name);
            }
            var sourceGenerics = target.GetGenericArguments();
            // This can only happen in constrained generic cases like:
            // Val GetVal<T>(T instance) where T : IValProvider
            // {
            //      return instance.GetVal();
            // }

            // However, there are two special cases that are supported:
            // x.GetHashCode(), x.ToString()
            // where GetHashCode and ToString are defined in Object.
            MethodInfo? actualTarget = null;
            if (target.DeclaringType == typeof(object))
            {
                var @params = target.GetParameters();
                var types = new Type[@params.Length];
                for (int i = 0, e = @params.Length; i < e; ++i)
                    types[i] = @params[i].ParameterType;
                actualTarget = constrainedType.GetMethod(
                    target.Name,
                    ConstraintMethodFlags,
                    null,
                    types,
                    null);
                if (actualTarget != null &&
                    actualTarget.DeclaringType != constrainedType)
                {
                    throw Location.GetNotSupportedException(
                        ErrorMessages.NotSupportedVirtualMethodCallToObject,
                        target.Name,
                        actualTarget.DeclaringType.AsNotNull(),
                        constrainedType);
                }
            }
            else
            {
                // Resolve the actual call target
                if (sourceGenerics.Length > 0)
                    target = target.GetGenericMethodDefinition();
                var interfaceMapping = constrainedType.GetInterfaceMap(
                    target.DeclaringType.AsNotNull());
                for (
                    int i = 0, e = interfaceMapping.InterfaceMethods.Length;
                    i < e;
                    ++i)
                {
                    if (interfaceMapping.InterfaceMethods[i] != target)
                        continue;
                    actualTarget = interfaceMapping.TargetMethods[i];
                    break;
                }
            }
            if (actualTarget == null)
            {
                throw Location.GetNotSupportedException(
                    ErrorMessages.NotSupportedVirtualMethodCall,
                    target.Name);
            }
            if (sourceGenerics.Length > 0 && !actualTarget.IsGenericMethodDefinition)
                actualTarget = actualTarget.GetGenericMethodDefinition();
            return sourceGenerics.Length > 0
                ? actualTarget.MakeGenericMethod(sourceGenerics)
                : actualTarget;
        }

        /// <summary>
        /// Realizes a virtual-call instruction.
        /// </summary>
        /// <param name="instruction">The current IL instruction.</param>
        private void MakeVirtualCall(ILInstruction instruction)
        {
            var method = instruction.GetArgumentAs<MethodInfo>();
            if (instruction.HasFlags(ILInstructionFlags.Constrained))
            {
                MakeVirtualCall(
                    method,
                    instruction.FlagsContext.Argument as Type);
            }
            else
            {
                MakeVirtualCall(method, null);
            }
        }

        /// <summary>
        /// Realizes a virtual-call instruction.
        /// </summary>
        /// <param name="target">The target method to invoke.</param>
        /// <param name="constrainedType">
        /// The target type on which to invoke the method.
        /// </param>
        private void MakeVirtualCall(MethodInfo target, Type? constrainedType)
        {
            if (constrainedType == null && IsComparer(target))
            {
                MakeComparerCall(target);
                return;
            }
            target = ResolveVirtualCallTarget(target, constrainedType);
            MakeCall(target);
        }

        /// <summary>
        /// Returns true for a method that only throws an exception, or checks a value and
        /// throws: the helpers of .NET (<c>ThrowHelper</c>) and of the C# compiler, and
        /// <c>ArgumentOutOfRangeException.ThrowIfNegative</c> and the like.
        /// </summary>
        /// <remarks>
        /// These checks are not made in kernels, like the bounds checks of views. The names
        /// count, since the attribute for such methods is removed from trimmed programs.
        /// </remarks>
        private static bool IsThrowHelper(MethodBase method) =>
            method is MethodInfo { IsStatic: true } info &&
            info.ReturnType == typeof(void) &&
            info.DeclaringType is { } type &&
            info.Name.StartsWith("Throw", StringComparison.Ordinal) &&
            (type.Name == "ThrowHelper" ||
            type.Name == "<PrivateImplementationDetails>" ||
            type.IsAssignableTo(typeof(Exception)));

        /// <summary>
        /// Returns true for a member of <see cref="EqualityComparer{T}"/> or
        /// <see cref="Comparer{T}"/>.
        /// </summary>
        private static bool IsComparer(MethodBase method) =>
            method.DeclaringType is { IsGenericType: true } type &&
            (type.GetGenericTypeDefinition() == typeof(EqualityComparer<>) ||
            type.GetGenericTypeDefinition() == typeof(Comparer<>));

        /// <summary>
        /// Realizes a call to the default comparer of a type, with which C# compares the
        /// fields of record structures and .NET the items of value tuples.
        /// </summary>
        /// <param name="target">The method of the comparer.</param>
        /// <remarks>
        /// There are no objects in kernels. The default comparer calls Equals, GetHashCode
        /// or CompareTo of the values, so the kernel does this directly.
        /// </remarks>
        [UnconditionalSuppressMessage("Trimming", "IL2065",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        [UnconditionalSuppressMessage("Trimming", "IL2070",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        [UnconditionalSuppressMessage("Trimming", "IL2075",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        private void MakeComparerCall(MethodInfo target)
        {
            var type = target.DeclaringType.AsNotNull().GetGenericArguments()[0];
            // The values of an enumeration are compared as numbers
            var valueType = type.IsEnum ? Enum.GetUnderlyingType(type) : type;
            MethodInfo? function = null;
            if (target.Name == nameof(GetHashCode))
            {
                function = ResolveVirtualCallTarget(
                    typeof(object).GetMethod(nameof(GetHashCode)).AsNotNull(),
                    valueType);
            }
            else
            {
                var definition = target.Name == nameof(Equals)
                    ? typeof(IEquatable<>)
                    : typeof(IComparable<>);
                foreach (var candidate in valueType.GetInterfaces())
                {
                    if (candidate.IsGenericType &&
                        candidate.GetGenericTypeDefinition() == definition &&
                        candidate.GetGenericArguments()[0] == valueType)
                    {
                        function = ResolveVirtualCallTarget(
                            candidate.GetMethods()[0],
                            valueType);
                    }
                }
                if (function is null)
                {
                    throw Location.GetNotSupportedException(
                        ErrorMessages.NotSupportedComparer,
                        type,
                        definition == typeof(IEquatable<>)
                            ? nameof(IEquatable<int>)
                            : nameof(IComparable<int>));
                }
            }

            // Take the values, then the comparer, which is of no use
            var irType = Builder.CreateType(type);
            var flags = type.IsUnsignedInt()
                ? ConvertFlags.TargetUnsigned
                : ConvertFlags.None;
            var second = target.GetParameters().Length > 1
                ? Block.Pop(irType, flags)
                : null;
            var first = Block.Pop(irType, flags);
            Block.Pop();

            // The value is the instance of the call: put it into memory
            var instance = CreateTempAlloca(irType);
            Builder.CreateStore(Location, instance, first);
            var values = ValueList.Create(2);
            values.Add(Builder.CreateAddressSpaceCast(
                Location,
                instance,
                MemoryAddressSpace.Generic));
            if (second != null)
                values.Add(second);
            CreateCall(function, ref values);
        }

        /// <summary>
        /// Realizes an indirect call instruction.
        /// </summary>
        /// <param name="signature">The target signature.</param>
        private void MakeCalli(object signature) =>
            throw Location.GetNotSupportedException(
                ErrorMessages.NotSupportedIndirectMethodCall,
                signature);

        /// <summary>
        /// Realizes a jump instruction.
        /// </summary>
        /// <param name="target">The target method to invoke.</param>
        private void MakeJump(MethodBase target) =>
            throw Location.GetNotSupportedException(
                ErrorMessages.NotSupportedMethodJump,
                target.Name);
    }
}
