// ---------------------------------------------------------------------------------------
//                                    SpawnDev.ILGPU
//
// File: InlineAddressParameterCalls.cs
//
// This file is part of the SpawnDev ILGPU fork and is distributed under the University of
// Illinois Open Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Analyses;
using ILGPU.IR.Analyses.TraversalOrders;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using System.Collections.Generic;
using System.Threading;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Inlines every remaining call whose target takes a pointer or view parameter (directly or inside a
    /// structure), regardless of the <see cref="Inliner"/>'s size caps and cumulative budget.
    /// </summary>
    /// <remarks>
    /// For backends whose function-definition emission cannot pass an address: the WGSL and GLSL generators
    /// do not marshal pointer/view parameters into helper functions. MEASURED 2026-09-27 (SpawnScene
    /// GpuEpipolarRansac): a 1,000+ IL helper taking <c>LocalMemory</c> views stayed a call once the kernel's
    /// inlining budget was spent, and the WGSL generator typed every view parameter
    /// <c>ptr&lt;storage, array&lt;f32&gt;&gt;</c>, declared the function-local array's alias as a plain
    /// <c>f32</c> and passed wrong arguments - Tint rejected the shader ("cannot assign
    /// 'ptr&lt;function, array&lt;f32, 72&gt;, read_write&gt;' to 'f32'") only at pipeline creation, in the
    /// browser. The CPU accelerator ran the same kernel correctly, so nothing earlier could see it.
    /// A call the generator cannot express must never reach it: inlining is always correct, at the cost of
    /// a larger shader (the budget exists for Wasm's local-count limit, which these backends do not share).
    /// This applies to <c>[MethodImpl(NoInlining)]</c> helpers too - for these backends the attribute cannot
    /// be honoured for an address-taking helper without miscompiling it.
    /// </remarks>
    public sealed class InlineAddressParameterCalls : OrderedTransformation
    {
        private readonly bool inlineBudgetSurvivors;
        private readonly bool keepGlobalViewCalls;

        /// <summary>
        /// <paramref name="inlineBudgetSurvivors"/>: also inline calls whose target IS marked
        /// <see cref="MethodFlags.Inline"/> but was left as a call once the <see cref="Inliner"/>'s cumulative
        /// budget ran out, or came into the kernel after it (the implementations of reductions and scans). For
        /// WebGPU, whose generator wrote them into the kernel itself before. All copies of a helper's shared array use one array
        /// (<see cref="MergeSharedArrays"/>). With <c>false</c> (WebGL: every surviving call is a GLSL function)
        /// only address-taking calls are inlined.
        /// </summary>
        public InlineAddressParameterCalls(bool inlineBudgetSurvivors = false)
            : this(inlineBudgetSurvivors, keepGlobalViewCalls: false)
        { }

        /// <summary>
        /// <paramref name="keepGlobalViewCalls"/>: leave a call to a NON-Inline helper (<c>[NoInlining]</c> / over the
        /// IL cap) as a call when every address-carrying argument is a plain view of GLOBAL memory (a sub-view of a kernel
        /// parameter, or of a kept helper's view parameter; <see cref="KeepsAsFunction"/>): the WebGPU generator emits such
        /// a helper once per tuple of kernel bindings, its views passed as element offsets. Calls passing
        /// local or shared memory, or a structure that carries an address, are still inlined (the case the transformation
        /// exists for). Without it, every view-taking helper was copied into every call site: SpawnDev.Codecs' VP9 decoder
        /// kernels reached 33-87 MB of WGSL (2026-11-09).
        /// </summary>
        public InlineAddressParameterCalls(bool inlineBudgetSurvivors, bool keepGlobalViewCalls)
        {
            this.inlineBudgetSurvivors = inlineBudgetSurvivors;
            this.keepGlobalViewCalls = keepGlobalViewCalls;
        }

        /// <summary>
        /// True when every argument of <paramref name="call"/> that carries an address is a view or pointer (not a
        /// structure containing one) of a supported element type (<see cref="IsHelperAbiElement"/>) whose origin is a
        /// parameter: of the KERNEL (a storage buffer), or of the calling helper (kept itself only when its own view
        /// arguments are such views; inlined anywhere else, the call is examined again in its new caller). Views of an
        /// allocation (local / shared memory), chosen at run time (phi, select) or loaded from memory are not. Address
        /// spaces are not inferred yet at this point (the arguments are Generic), so the origin is traced instead.
        /// A POINTER argument qualifies when it is the address of a whole local variable of the caller (a <c>ref</c> to a
        /// local structure or scalar: WGSL <c>ptr&lt;function, T&gt;</c>) or the caller's own such pointer parameter, and
        /// its element carries no address and is not a bool (bool locals have their own lowering).
        /// </summary>
        public static bool PassesOnlyGlobalViews(MethodCall call)
        {
            for (int i = 0, e = call.Count; i < e; ++i)
            {
                var type = call[i].Type;
                if (!CarriesAddress(type))
                    continue;
                if (type is PointerType pointer)
                {
                    if (!IsLocalVariableAddress(call[i])
                        || CarriesAddress(pointer.ElementType)
                        || pointer.ElementType is PrimitiveType { BasicValueType: BasicValueType.Int1 })
                        return false;
                    continue;
                }
                if (type is not ViewType view || !IsHelperAbiElement(view.ElementType) || !OriginatesFromKernelParameter(call[i]))
                    return false;
            }
            return true;
        }

        /// <summary>
        /// True when <paramref name="value"/> is, through address-space casts, a LOCAL allocation (a whole function-scope
        /// variable; not an array allocation, whose view is a different case) or a pointer parameter of the caller.
        /// </summary>
        private static bool IsLocalVariableAddress(Value value)
        {
            value = value.Resolve();
            while (value is AddressSpaceCast cast)
                value = cast.Value.Resolve();
            return value switch
            {
                Alloca alloca => alloca.AddressSpace == MemoryAddressSpace.Local && alloca.IsSimpleAllocation,
                Parameter parameter => parameter.ParameterType is PointerType,
                _ => false,
            };
        }

        /// <summary>
        /// The helper-function view ABI (Plans/view-helpers-as-functions-2026-11-09.md): a call whose view arguments are
        /// all parameter views of a supported element type (<see cref="PassesOnlyGlobalViews"/>), to a helper that (with
        /// everything it calls) has no atomics, barriers, warp / broadcast operations, grid / group indices or shared
        /// memory. In the kernel, the kernel must use no atomics anywhere (checked once there: a helper called from a kept
        /// helper is only emitted through that kernel call, and inlined into a kernel it is examined again).
        /// </summary>
        private static bool KeepsAsFunction(Method caller, Method target, MethodCall call) =>
            // the caller's body must end up generated by the WebGPU KERNEL generator: the kernel itself, a helper it emits
            // per binding tuple (non-Inline, taking an address), or an Inline-flagged helper (inlined into its caller here,
            // where the kept call is examined again). Not a plain fn-def helper (the function generator cannot call those
            // functions). Leaving Inline-flagged callers out copied the whole of SpawnDev.Codecs'
            // InverseTransformAdd into the VP9 kernel once more (59k lines instead of 44k).
            (caller.HasFlags(MethodFlags.EntryPoint)
                || caller.HasFlags(MethodFlags.Inline)
                || TakesAddress(caller))
            && PassesOnlyGlobalViews(call)
            && !UsesSynchronization(target, new HashSet<Method>(), sharedToo: true)
            && (!caller.HasFlags(MethodFlags.EntryPoint) || !UsesSynchronization(caller, new HashSet<Method>(), sharedToo: false));

        /// <summary>
        /// True when <paramref name="method"/> or anything it calls contains an atomic, a barrier, a memory barrier, a warp
        /// shuffle / broadcast, a grid / group / warp index or dimension, or a shared-memory allocation; with
        /// <paramref name="sharedToo"/> false (the kernel-wide check) only atomics count.
        /// </summary>
        private static bool UsesSynchronization(Method method, HashSet<Method> visited, bool sharedToo)
        {
            if (!visited.Add(method) || !method.HasImplementation)
                return false;
            foreach (var block in method.Blocks)
                foreach (var entry in block)
                {
                    switch (entry.Value)
                    {
                        case AtomicValue:
                            return true;
                        case BarrierOperation or MemoryBarrier or Broadcast or ShuffleOperation when sharedToo:
                            return true;
                        // Grid / group / warp / lane indices and dimensions are builtins of the kernel's entry point: a
                        // module-scope helper function cannot see them, so such a helper stays inlined
                        case DeviceConstantValue when sharedToo:
                            return true;
                        case Alloca alloca when sharedToo && alloca.AddressSpace == MemoryAddressSpace.Shared:
                            return true;
                        case MethodCall nested when UsesSynchronization(nested.Target, visited, sharedToo):
                            return true;
                    }
                }
            return false;
        }

        /// <summary>
        /// Element types the WGSL helper-function view ABI (binding pointer + element offset) supports: plain 32-bit
        /// (<c>array&lt;i32|u32|f32&gt;</c>), the sub-word types packed into <c>array&lt;atomic&lt;u32&gt;&gt;</c>, and (5.4.66)
        /// 64-bit long / ulong / double (two u32 words per element: the helper's element offset doubles into words as the
        /// kernel's own accesses do). Packed 4-bit and structure elements keep the inlining path. Before 64-bit qualified, a
        /// [NoInlining] helper taking an ArrayView&lt;long&gt; was copied into every call site (SpawnDev.Codecs' VP8L FastSLog2,
        /// ~100k characters of WGSL a copy, one kernel 1.02M; Geordi 2026-12-08; BackendTestBase.WideViewHelperFunctions).
        /// </summary>
        private static bool IsHelperAbiElement(TypeNode elementType) =>
            elementType is PrimitiveType primitive && primitive.BasicValueType switch
            {
                BasicValueType.Int8 or BasicValueType.Int16 or BasicValueType.Int32 or
                BasicValueType.Float16 or BasicValueType.BFloat16 or BasicValueType.Float32 or
                BasicValueType.Float8E4M3 or BasicValueType.Float8E5M2 => true,
                BasicValueType.Int64 or BasicValueType.Float64 => true,
                _ => false,
            };

        /// <summary>
        /// Follows sub-views and address-space casts back to a parameter (of the kernel: a storage buffer; of a helper: a
        /// view rooted at one when that helper is kept), to a view field of one (an ArrayView1D kernel parameter is a
        /// structure whose field 0 is the view), or to a view of a LOCAL array of the caller (LocalMemory). Exactly the shapes the WebGPU generator resolves to a binding and an element
        /// offset (WGSLKernelFunctionGenerator.ViewArgumentRoot); a view rebuilt from an element address, a view cast to
        /// another element type, a view chosen at run time (phi, select), loaded from memory or of an allocation (local /
        /// shared memory) is not.
        /// </summary>
        private static bool OriginatesFromKernelParameter(Value value)
        {
            for (int guard = 0; guard < 256; guard++)
            {
                value = value.Resolve();
                switch (value)
                {
                    case Parameter:
                        return true;
                    case SubViewValue subView:
                        value = subView.Source;
                        continue;
                    case AddressSpaceCast cast:
                        value = cast.Value;
                        continue;
                    case GetField getField when getField.ObjectValue.Resolve() is Parameter:
                        return true;
                    // a view of a LOCAL array of the caller (LocalMemory.Allocate): WGSL ptr<function, array<T, N>>
                    case NewView newView when newView.Pointer.Resolve() is Alloca alloca
                        && alloca.AddressSpace == MemoryAddressSpace.Local:
                        return true;
                    default:
                        return false;
                }
            }
            return false;
        }

        /// <summary>True when <paramref name="type"/> is, or (for a structure) contains, a pointer or view.</summary>
        public static bool CarriesAddress(TypeNode type)
        {
            if (type.IsViewOrPointerType)
                return true;
            if (type is StructureType structure)
            {
                foreach (var (fieldType, _) in structure)
                    if (CarriesAddress(fieldType))
                        return true;
            }
            return false;
        }

        /// <summary>
        /// Numbers the shared arrays of a function whose call is about to be inlined. Every copy keeps the number.
        /// </summary>
        private static void NumberSharedArrays(Method method)
        {
            foreach (var block in method.Blocks)
                foreach (var entry in block)
                {
                    if (entry.Value is Alloca { AddressSpace: MemoryAddressSpace.Shared, SharedArrayNumber: 0 } alloca)
                        alloca.SharedArrayNumber = Interlocked.Increment(ref sharedArrayCounter);
                }
        }

        private static long sharedArrayCounter;

        /// <summary>
        /// Makes one array of all copies of a function's shared array. The function has one array however often it is
        /// called, and a copy for each call multiplies the workgroup storage (MEASURED 2026-09-27: radix sort's scan
        /// helpers went from 16 KB to 48 KB, over WebGPU's limit of 32 KB, 112 tests failed).
        /// </summary>
        private static void MergeSharedArrays(Method.Builder builder)
        {
            var copies = new SortedDictionary<long, List<Alloca>>();
            foreach (var block in builder.ComputeBlockCollection<ReversePostOrder>())
                foreach (var entry in block)
                {
                    if (!(entry.Value is Alloca alloca) || alloca.SharedArrayNumber == 0)
                        continue;
                    if (!copies.TryGetValue(alloca.SharedArrayNumber, out var list))
                        copies.Add(alloca.SharedArrayNumber, list = new List<Alloca>());
                    list.Add(alloca);
                }
            // The first block of the method runs before all copies
            var entryBuilder = builder[builder.EntryBlock];
            foreach (var (number, list) in copies)
            {
                if (list.Count < 2)
                    continue;
                var first = list[0];
                entryBuilder.SetupInsertPositionToStart();
                Value array;
                if (first.IsDynamicAllocation)
                {
                    array = entryBuilder.CreateDynamicAllocaArray(
                        first.Location,
                        first.AllocaType,
                        MemoryAddressSpace.Shared);
                }
                else
                {
                    Value length = entryBuilder.CreateUndefined();
                    if (first.IsArrayAllocation(out var constant))
                    {
                        length = entryBuilder.CreatePrimitiveValue(
                            first.Location,
                            constant.BasicValueType,
                            constant.RawValue);
                    }
                    array = entryBuilder.CreateStaticAllocaArray(
                        first.Location,
                        length,
                        first.AllocaType,
                        MemoryAddressSpace.Shared);
                }
                ((Alloca)array).SharedArrayNumber = number;
                foreach (var alloca in list)
                {
                    if (alloca.ArrayLength.Resolve() is DynamicMemoryLengthValue dynamicLength)
                    {
                        dynamicLength.Replace(((Alloca)array).ArrayLength);
                        builder[dynamicLength.BasicBlock].Remove(dynamicLength);
                    }
                    alloca.Replace(array);
                    builder[alloca.BasicBlock].Remove(alloca);
                }
            }
            entryBuilder.SetupInsertPositionToEnd();
        }

        /// <summary>
        /// True when <paramref name="method"/>, or anything it calls, reads a device constant (a grid / group / warp
        /// index or dimension, the warp size, the dynamic shared-memory length).
        /// </summary>
        private static bool ReadsDeviceConstants(Method method, HashSet<Method> visited)
        {
            if (!visited.Add(method) || !method.HasImplementation)
                return false;
            foreach (var block in method.Blocks)
                foreach (var entry in block)
                {
                    if (entry.Value is DeviceConstantValue)
                        return true;
                    if (entry.Value is MethodCall call && ReadsDeviceConstants(call.Target, visited))
                        return true;
                }
            return false;
        }

        /// <summary>True when any parameter of <paramref name="method"/> carries an address.</summary>
        public static bool TakesAddress(Method method)
        {
            foreach (var param in method.Parameters)
                if (CarriesAddress(param.ParameterType))
                    return true;
            return false;
        }

        private bool InlineCalls(Method.Builder builder, ref BasicBlock currentBlock)
        {
            foreach (var valueEntry in currentBlock)
            {
                if (!(valueEntry.Value is MethodCall call))
                    continue;
                var target = call.Target;
                if (!target.HasImplementation || target == builder.Method)
                    continue;
                bool inline;
                if (!inlineBudgetSurvivors)
                {
                    // WebGL: every call left in the IR becomes a GLSL function, which cannot take an address.
                    inline = TakesAddress(target);
                }
                else if (target.HasFlags(MethodFlags.Inline))
                {
                    // WebGPU budget survivor: the Inliner's cumulative budget left this call as a call, or the
                    // implementation of a reduction or scan: inlined. With keepGlobalViewCalls, a survivor that
                    // takes views / references the WebGPU generator can emit as a function STAYS a call: the
                    // budget ran out because too much was inlined, and inlining every survivor anyway made one
                    // function of thousands of vars x branches - SpawnDev.Codecs' VP9 CompressedHeaderKernel
                    // (~30 DiffUpdate copies in unrolled loops, 8,118 vars x 7,483 branches) took Chrome's GPU
                    // process past 4 GB in Tint (Geordi, 2026-11-09). [AggressiveInlining] (ForceInline) still
                    // inlines: the attribute is the author's choice.
                    inline = !(keepGlobalViewCalls
                        && !target.HasFlags(MethodFlags.ForceInline)
                        && TakesAddress(target)
                        && KeepsAsFunction(builder.Method, target, call));
                }
                else
                {
                    // WebGPU non-Inline helper ([NoInlining] / over the IL cap): a WGSL fn-def, which can take a
                    // storage-buffer view (ptr<storage>) but not a local / shared / struct-carried address. Nor can it
                    // read a grid / group / warp index or dimension: those are builtins of the entry point (main's
                    // parameters), so a helper reading one named an undeclared identifier and the pipeline failed to
                    // build (GroupModel_HelperReadsGridAndGroupIndices_2DGroups, 2026-12-01): inline it.
                    inline = (TakesAddress(target) && !(keepGlobalViewCalls && KeepsAsFunction(builder.Method, target, call)))
                        || ReadsDeviceConstants(target, new HashSet<Method>());
                }
                if (!inline)
                    continue;
                NumberSharedArrays(target);
                var tempBlock = builder[currentBlock].SpecializeCall(call);
                currentBlock = tempBlock.BasicBlock;
                return true;
            }
            return false;
        }

        /// <summary>Applies the transformation (same block walk as <see cref="Inliner"/>).</summary>
        protected override bool PerformTransformation(
            IRContext context,
            Method.Builder builder,
            Landscape landscape,
            Landscape.Entry current)
        {
            var processed = builder.SourceBlocks.CreateSet();
            var toProcess = new Stack<BasicBlock>();
            bool result = false;
            var currentBlock = builder.EntryBlock;
            while (true)
            {
                if (processed.Add(currentBlock))
                {
                    if (InlineCalls(builder, ref currentBlock))
                    {
                        result = true;
                        continue;
                    }
                    var successors = currentBlock.CurrentSuccessors;
                    if (successors.Length > 0)
                    {
                        currentBlock = successors[0];
                        for (int i = 1, e = successors.Length; i < e; ++i)
                            toProcess.Push(successors[i]);
                        continue;
                    }
                }
                if (toProcess.Count < 1)
                    break;
                currentBlock = toProcess.Pop();
            }
            if (result)
                MergeSharedArrays(builder);
            return result;
        }
    }
}
