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
using System.Reflection;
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
        /// Registers the reductions and scans of a group and of a warp. OpenCL has functions
        /// for some operations, and some devices have none of them. Ours do the rest: they
        /// call <see cref="IScanReduceOperation{T}.Apply(T, T)"/>.
        /// </summary>
        /// <param name="manager">The current manager.</param>
        [UnconditionalSuppressMessage("Trimming", "IL2111",
            Justification = TrimmingAnnotations.SelfRegistrar)]
        private static void RegisterReductionsAndScans(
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
                // The last one that can handle a device and an operation is used
                var ofGroup = AlgorithmContext.GroupExtensionsType.GetMethod(
                    name,
                    AlgorithmContext.IntrinsicBindingFlags)
                    .ThrowIfNull();
                manager.RegisterMethod(ofGroup, new CLIntrinsic(
                    typeof(CLSharedMemoryGroupExtensions),
                    name,
                    IntrinsicImplementationMode.Redirect));
                manager.RegisterMethod(ofGroup, new CLIntrinsic(
                    CLGroupExtensionsType,
                    "Generate" + name,
                    IntrinsicImplementationMode.GenerateCode)
                {
                    Devices = capabilities => capabilities.GroupFunctions,
                    TypeArguments = IsOperationOfOpenCL,
                });

                var ofWarp = AlgorithmContext.WarpExtensionsType.GetMethod(
                    name,
                    AlgorithmContext.IntrinsicBindingFlags)
                    .ThrowIfNull();
                manager.RegisterMethod(ofWarp, new CLIntrinsic(
                    typeof(CLBroadcastWarpExtensions),
                    name,
                    IntrinsicImplementationMode.Redirect));
                manager.RegisterMethod(ofWarp, new CLIntrinsic(
                    typeof(CLShuffleWarpExtensions),
                    name,
                    IntrinsicImplementationMode.Redirect)
                {
                    Devices = capabilities => capabilities.SubGroupShuffle,
                });
                manager.RegisterMethod(ofWarp, new CLIntrinsic(
                    CLWarpExtensionsType,
                    "Generate" + name,
                    IntrinsicImplementationMode.GenerateCode)
                {
                    TypeArguments = IsOperationOfOpenCL,
                });
                manager.RegisterMethod(ofWarp, new CLIntrinsic(
                    typeof(CLSingleThreadWarpExtensions),
                    name,
                    IntrinsicImplementationMode.Redirect)
                {
                    Devices = capabilities => !capabilities.SubGroups,
                });
            }
        }

        /// <summary>
        /// The <see cref="GetCLCommand{T, TOperation}"/> method.
        /// </summary>
        private static readonly MethodInfo GetCLCommandMethod =
            typeof(CLContext).GetMethod(
                nameof(GetCLCommand),
                BindingFlags.Static | BindingFlags.NonPublic)
                .ThrowIfNull();

        /// <summary>
        /// Returns the name of an operation in OpenCL C.
        /// </summary>
        private static string GetCLCommand<T, TOperation>()
            where T : unmanaged
            where TOperation : struct, IScanReduceOperation<T> =>
            default(TOperation).CLCommand;

        /// <summary>
        /// Returns true if OpenCL has functions for an operation: it has a name, and they
        /// exist for its type.
        /// </summary>
        /// <param name="typeArguments">The element type and the operation.</param>
        [UnconditionalSuppressMessage("Trimming", "IL2060",
            Justification = TrimmingAnnotations.UnconstrainedGeneric)]
        private static bool IsOperationOfOpenCL(Type[] typeArguments) =>
            typeArguments[0].GetBasicValueType() is
                BasicValueType.Int32 or BasicValueType.Int64 or
                BasicValueType.Float16 or BasicValueType.Float32 or
                BasicValueType.Float64 &&
            !string.IsNullOrWhiteSpace(
                GetCLCommandMethod.MakeGenericMethod(typeArguments).Invoke(null, null)
                as string);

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

            var clCommand = default(TScanReduce).CLCommand;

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
    }
}
