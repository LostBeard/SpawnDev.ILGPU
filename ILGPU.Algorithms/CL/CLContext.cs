// ---------------------------------------------------------------------------------------
//                                   ILGPU Algorithms
//                        Copyright (c) 2019-2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLContext.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Backends;
using ILGPU.Backends.OpenCL;
using ILGPU.IR;
using ILGPU.IR.Intrinsics;
using ILGPU.IR.Values;
using ILGPU.Runtime.OpenCL;
using ILGPU.Util;
using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Diagnostics.CodeAnalysis;

namespace ILGPU.Algorithms.CL
{
    /// <summary>
    /// Manages custom CL-specific intrinsics.
    /// </summary>
    static partial class CLContext
    {
        /// <summary>
        /// The <see cref="CLGroupExtensions"/> type.
        /// </summary>
        [DynamicallyAccessedMembers(TrimmingAnnotations.HandlerMethods)]
        internal static readonly Type CLGroupExtensionsType = typeof(CLGroupExtensions);

        /// <summary>
        /// The <see cref="CLWarpExtensions"/> type.
        /// </summary>
        [DynamicallyAccessedMembers(TrimmingAnnotations.HandlerMethods)]
        internal static readonly Type CLWarpExtensionsType = typeof(CLWarpExtensions);

        /// <summary>
        /// Registers an intrinsic mapping.
        /// </summary>
        /// <param name="manager">The current manager.</param>
        /// <param name="sourceType">The source type.</param>
        /// <param name="targetType">The target type.</param>
        /// <param name="name">The method name to register.</param>
        private static void RegisterIntrinsicMapping(
            IntrinsicImplementationManager manager,
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type sourceType,
            [DynamicallyAccessedMembers(TrimmingAnnotations.HandlerMethods)]
            Type targetType,
            string name)
        {
            var sourceMethod = sourceType.GetMethod(
                name,
                AlgorithmContext.IntrinsicBindingFlags)
                .ThrowIfNull();
            manager.RegisterMethod(
                sourceMethod,
                new CLIntrinsic(targetType, name, IntrinsicImplementationMode.Redirect));
        }

        /// <summary>
        /// Registers an intrinsic mapping using a code generator.
        /// </summary>
        /// <param name="manager">The current manager.</param>
        /// <param name="sourceType">The source type.</param>
        /// <param name="targetType">The target type.</param>
        /// <param name="name">The method name to register.</param>
        /// <param name="codeGeneratorName">
        /// The name of the code generator to register.
        /// </param>
        private static void RegisterIntrinsicCodeGenerator(
            IntrinsicImplementationManager manager,
            [DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
            Type sourceType,
            [DynamicallyAccessedMembers(TrimmingAnnotations.HandlerMethods)]
            Type targetType,
            string name,
            string codeGeneratorName)
        {
            var sourceMethod = sourceType.GetMethod(
                name,
                AlgorithmContext.IntrinsicBindingFlags)
                .ThrowIfNull();
            manager.RegisterMethod(
                sourceMethod,
                new CLIntrinsic(
                    targetType,
                    codeGeneratorName,
                    IntrinsicImplementationMode.GenerateCode));
        }

        /// <summary>
        /// Registers the reductions and scans of a group for devices without OpenCL's.
        /// </summary>
        /// <param name="manager">The current manager.</param>
        [UnconditionalSuppressMessage("Trimming", "IL2111",
            Justification = TrimmingAnnotations.SelfRegistrar)]
        private static void RegisterWithoutGroupFunctions(
            IntrinsicImplementationManager manager)
        {
            foreach (var name in new[]
            {
                nameof(GroupExtensions.Reduce),
                nameof(GroupExtensions.AllReduce),
                nameof(GroupExtensions.ExclusiveScan),
                nameof(GroupExtensions.InclusiveScan),
            })
            {
                manager.RegisterMethod(
                    AlgorithmContext.GroupExtensionsType.GetMethod(
                        name,
                        AlgorithmContext.IntrinsicBindingFlags)
                        .ThrowIfNull(),
                    new CLIntrinsic(
                        typeof(CLSharedMemoryGroupExtensions),
                        name,
                        IntrinsicImplementationMode.Redirect)
                    {
                        WithoutGroupFunctions = true,
                    });
            }
        }

        /// <summary>
        /// Registers an XMath replacement mapping using a code generator.
        /// </summary>
        /// <param name="manager">The current manager.</param>
        /// <param name="targetType">The target type.</param>
        /// <param name="functionName">The method name to register.</param>
        /// <param name="codeGeneratorName">
        /// The name of the code generator to register.
        /// </param>
        /// <param name="types">The argument types for the target method.</param>
        private static void RegisterXMathCodeGenerator(
            IntrinsicImplementationManager manager,
            [DynamicallyAccessedMembers(TrimmingAnnotations.HandlerMethods)]
            Type targetType,
            string functionName,
            string codeGeneratorName,
            params Type[] types)
        {
            manager.RegisterMethod(
                AlgorithmContext.XMathType.GetMethod(
                    functionName,
                    AlgorithmContext.IntrinsicBindingFlags,
                    null,
                    types,
                    null)
                    .ThrowIfNull(),
                new CLIntrinsic(
                    targetType,
                    codeGeneratorName,
                    IntrinsicImplementationMode.GenerateCode));
        }

        /// <summary>
        /// The reductions of a group in OpenCL C.
        /// </summary>
        internal const string GroupReduceOperation = "work_group_reduce_";

        /// <summary>
        /// The start of the names of OpenCL's exclusive scans of a sub-group.
        /// </summary>
        internal const string WarpExclusiveScanOperation = "sub_group_scan_exclusive_";

        /// <summary>
        /// Generates an intrinsic reduce.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TScanReduce">The reduction logic.</typeparam>
        /// <param name="backend">The current backend.</param>
        /// <param name="codeGenerator">The code generator.</param>
        /// <param name="value">The value to generate code for.</param>
        /// <param name="scanReduceOperation">The basic reduction operation.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void GenerateScanReduce<T, TScanReduce>(
            CLBackend backend,
            CLCodeGenerator codeGenerator,
            Value value,
            string scanReduceOperation)
            where T : struct
            where TScanReduce : struct, IScanReduceOperation<T>
        {
            // Allocate target and load source argument
            var reduce = value.AsNotNullCast<MethodCall>();
            var sourceValue = codeGenerator.Load(reduce[0]);
            var target = codeGenerator.Allocate(value);

            // Resolve OpenCL command
            TScanReduce scanReduce = default;
            if (!backend.Capabilities.SubGroups &&
                scanReduceOperation.StartsWith("sub_group_", StringComparison.Ordinal))
            {
                // A warp of one thread
                using var ofOne = codeGenerator.BeginStatement(target);
                ofOne.AppendCast(typeof(T).GetArithmeticBasicValueType());
                if (scanReduceOperation == WarpExclusiveScanOperation)
                    AppendConstant(ofOne, scanReduce.Identity);
                else
                    ofOne.Append(sourceValue);
                return;
            }
            var clCommand = scanReduce.CLCommand;
            if (string.IsNullOrWhiteSpace(clCommand))
                throw new InvalidCodeGenerationException();

            // NVIDIA's driver compiles the work-group functions, but says that the device
            // has none (CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT is 0), so this is
            // no fault to report: work_group_reduce_min and work_group_reduce_max count
            // the threads that are missing in a group's last 32 as 0 (driver 621.14):
            // the minimum of positive numbers and the maximum of negative ones are 0 in
            // a group of 100. The scans are right, and the last thread's inclusive scan
            // is the reduction. Test: WarpGroupOperations_GroupReduce.
            bool lastThirtyTwo = backend.Vendor == CLDeviceVendor.Nvidia &&
                scanReduceOperation == GroupReduceOperation &&
                clCommand != "add";

            using var statement = codeGenerator.BeginStatement(target);
            if (lastThirtyTwo)
            {
                statement.AppendCommand(
                    "get_local_size(0) * get_local_size(1) * get_local_size(2) % 32" +
                    " == 0 ?");
            }
            AppendCall(statement, scanReduceOperation);
            if (lastThirtyTwo)
            {
                statement.AppendCommand(": work_group_broadcast(");
                AppendCall(statement, "work_group_scan_inclusive_");
                statement.AppendCommand(
                    ", get_local_size(0) - 1, get_local_size(1) - 1," +
                    " get_local_size(2) - 1)");
            }

            void AppendCall(CLCodeGenerator.StatementEmitter emitter, string operation)
            {
                emitter.AppendCommand(operation + clCommand);
                emitter.BeginArguments();
                emitter.AppendCast(typeof(T).GetArithmeticBasicValueType());
                emitter.Append(sourceValue);
                emitter.EndArguments();
            }
        }

        /// <summary>
        /// Appends the value of a primitive type.
        /// </summary>
        private static void AppendConstant<T>(
            CLCodeGenerator.StatementEmitter emitter,
            T value)
            where T : struct
        {
            switch (value)
            {
                case Half half:
                    emitter.AppendConstant(half);
                    break;
                case float number:
                    emitter.AppendConstant(number);
                    break;
                case double number:
                    emitter.AppendConstant(number);
                    break;
                case ulong number:
                    emitter.AppendConstant(number);
                    break;
                case IConvertible number:
                    emitter.AppendConstant(
                        number.ToInt64(CultureInfo.InvariantCulture));
                    break;
                default:
                    throw new InvalidCodeGenerationException();
            }
        }
    }
}
