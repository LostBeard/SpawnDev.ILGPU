// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2022-2024 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityCodeGenerator.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Uncomment this line to or define a preprocessor symbol to enable detailed Velocity
// accelerator debugging:
// #define DEBUG_VELOCITY

using System.Diagnostics.CodeAnalysis;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.IL;
using ILGPU.Backends.Velocity.Analyses;
using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Reflection.Emit;

namespace ILGPU.Backends.Velocity
{
    /// <summary>
    /// Static helper class for Velocity code generation.
    /// </summary>
    static class VelocityCodeGenerator
    {
        #region Constants

        /// <summary>
        /// The parameter index of all execution contexts.
        /// </summary>
        public const int ExecutionContextIndex = 0;

        /// <summary>
        /// The parameter index of the current global index.
        /// </summary>
        public const int GlobalIndexScalar = 1;

        /// <summary>
        /// The parameter index of the current group dimension.
        /// </summary>
        public const int GroupDimIndexScalar = 2;
        /// <summary>
        ///
        /// The parameter index of the current grid dimension.
        /// </summary>
        public const int GridDimIndexScalar = 3;

        /// <summary>
        /// The parameter index of all masks.
        /// </summary>
        public const int MaskParameterIndex = 4;

        /// <summary>
        /// The method parameter offset for all parameters.
        /// </summary>
        public const int MethodParameterOffset = 5;

        #endregion
    }

    /// <summary>
    /// Generates vectorized MSIL instructions out of IR values.
    /// </summary>
    /// <typeparam name="TILEmitter">The IL emitter type.</typeparam>
    /// <remarks>The code needs to be prepared for this code generator.</remarks>
    abstract partial class VelocityCodeGenerator<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicConstructors)] TILEmitter> :
        IBackendCodeGenerator<object>
        where TILEmitter : struct, IILEmitter
    {
        #region Nested Types

        /// <summary>
        /// Creation arguments passed to a constructor.
        /// </summary>
        /// <param name="Specializer">The current target specializer</param>
        /// <param name="Module">The current generation module.</param>
        /// <param name="EntryPoint">The current entry point.</param>
        public readonly record struct GeneratorArgs(
            VelocityTargetSpecializer Specializer,
            VelocityGenerationModule Module,
            EntryPoint EntryPoint);

        #endregion

        #region Instance

        /// <summary>
        /// Maps blocks to labels.
        /// </summary>
        private readonly Dictionary<BasicBlock, ILLabel> blockLookup =
            new(new BasicBlock.Comparer());

        /// <summary>
        /// The masks analysis holding information about the masks being required.
        /// </summary>
        private readonly VelocityMasks<TILEmitter> masks;

        /// <summary>
        /// A dictionary mapping values to IL locals.
        /// </summary>
        private readonly Dictionary<Value, ILLocal> locals = new();

        /// <summary>
        /// Values defined in a loop and used after it: the loop their block is
        /// innermost in, and a local holding each lane's value at the time the lane
        /// left that loop (see <see cref="CaptureLoopExitValues"/>).
        /// </summary>
        private readonly Dictionary<Value, (Loops<IR.Analyses.TraversalOrders.ReversePostOrder, IR.Analyses.ControlFlowDirection.Forwards>.Node Loop, ILLocal Local)>
            loopExitValues = new();

        /// <summary>The values of <see cref="loopExitValues"/> per loop.</summary>
        private readonly Dictionary<Loops<IR.Analyses.TraversalOrders.ReversePostOrder, IR.Analyses.ControlFlowDirection.Forwards>.Node, List<Value>>
            loopLiveOuts = new();

        /// <summary>The block whose code is being generated (null outside the blocks).</summary>
        private BasicBlock? currentBlock;

        /// <summary>
        /// Locals shared by the values used only in the block that defines them, per
        /// vectorized type (all of them), and the ones free at this point of the current
        /// block. A method's IL has at most 65536 locals (ldloc takes a 16-bit index),
        /// and one local per IR value ran past that in big kernels (SpawnDev.Codecs'
        /// CELT encoder: invalid IL, "Common Language Runtime detected an invalid
        /// program"). Such a value is dead after its last use in the block, so a later
        /// value of the block takes its local; blocks are emitted once each, and every
        /// iteration of a loop recomputes a block's values before it uses them, so each
        /// block starts with all of them free.
        /// </summary>
        private readonly Dictionary<Type, List<ILLocal>> blockLocalPool = new();
        private readonly Dictionary<Type, Stack<ILLocal>> freeBlockLocals = new();
        /// <summary>The values of the current block holding a shared local, by the
        /// position in the block of their last use (the terminator's is the block's
        /// value count).</summary>
        private readonly Dictionary<Value, int> blockLocalLastUse = new();
        private readonly Dictionary<int, List<Value>> blockLocalReleases = new();
        /// <summary>Per shared local in use (by local index), how many live values of the
        /// block hold it: the value it was taken for and the values aliasing it.</summary>
        private readonly Dictionary<int, int> blockLocalHolders = new();

        /// <summary>
        /// Temporary locals for initialization.
        /// </summary>
        private readonly Dictionary<TypeNode, ILLocal> nullLocals = new();

        /// <summary>
        /// The blocks whose code never runs without an active lane.
        /// </summary>
        private readonly VelocityActiveBlocks activeBlocks;

        private readonly PhiBindings phiBindings;
        private readonly Dictionary<Value, ILLocal> intermediatePhis;

        /// <summary>
        /// Constructs a new IL code generator.
        /// </summary>
        /// <param name="args">The generator args to use.</param>
        /// <param name="method">The current method to generate code for.</param>
        /// <param name="allocas">All allocations of the current method.</param>
        protected VelocityCodeGenerator(
            in GeneratorArgs args,
            Method method,
            Allocas allocas,
            int firstUniformParameter)
        {
            Module = args.Module;
            Specializer = args.Specializer;

            // Creates a new IL emitter
            Method = method;
            Allocas = allocas;
            if (typeof(TILEmitter) == typeof(DebugILEmitter))
            {
                Emitter = (TILEmitter)Activator.CreateInstance(
                    typeof(DebugILEmitter),
                    Console.Out).AsNotNull();
            }
            else
            {
                Emitter = (TILEmitter)Activator.CreateInstance(
                    typeof(TILEmitter),
                    Module.GetILGenerator(method)).AsNotNull();
            }

            // Create a new vector masks analysis instance
            masks = new(method.Blocks, Emitter, Specializer);

            // Determine all values that are the same in every lane
            shapes = new(
                method.Blocks,
                masks.Loops,
                parameter => parameter.Index >= firstUniformParameter);

            // The thread index of an implicitly grouped kernel is the parameter before the uniform ones (the phis below
            // ask for it already)
            if (firstUniformParameter == 1)
            {
                indexParameter = method.Parameters[0];
                isLinearIndex = args.EntryPoint.NumFlattendedIndexParameters < 2;
            }

            // Determine all blocks that never run without a lane
            activeBlocks = new(masks.EmissionOrder, masks.Loops, masks.GetFirstExit);

            // Determine all phi bindings
            phiBindings = PhiBindings.Create(
                Method.Blocks,
                (_, phiValue) => Declare(phiValue));
            intermediatePhis = new Dictionary<Value, ILLocal>(
                phiBindings.MaxNumIntermediatePhis);

            // Declare a label for each block
            foreach (var block in method.Blocks)
                blockLookup[block] = Emitter.DeclareLabel();
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the current generation module.
        /// </summary>
        public VelocityGenerationModule Module { get; }

        /// <summary>
        /// Returns the current type generator being used.
        /// </summary>
        public VelocityTypeGenerator TypeGenerator => Module.TypeGenerator;

        /// <summary>
        /// Returns the current method.
        /// </summary>
        public Method Method { get; }

        /// <summary>
        /// Returns all allocations.
        /// </summary>
        public Allocas Allocas { get; }

        /// <summary>
        /// Returns the current emitter.
        /// </summary>
        public TILEmitter Emitter { get; }

        /// <summary>
        /// Returns the underlying target specializer.
        /// </summary>
        public VelocityTargetSpecializer Specializer { get; }

        #endregion

        #region IBackendCodeGenerator

        /// <summary>
        /// Perform no operation.
        /// </summary>
        public void GenerateHeader(object builder)
        {
            // We do not need to generate any headers
        }

        /// <summary>
        /// Generates an MSIL runtime method.
        /// </summary>
        public abstract void GenerateCode();

        /// <summary>
        /// Completes the method, and says so when it is too large for .NET's JIT to optimize:
        /// the results stay right, but everything in it runs many times slower.
        /// </summary>
        protected void FinishCode()
        {
            Emitter.Finish();
            if (Emitter is CompactILEmitter { JitLimit: { } limit })
            {
                Trace.WriteLine(
                    $"ILGPU: Velocity kernel '{Method.Name}' is too large for .NET's JIT to " +
                    $"optimize ({limit}), it will be slow. Unroll less in it, or split it.");
            }
        }

        /// <summary>
        /// Perform no operation.
        /// </summary>
        public void GenerateConstants(object builder)
        {
            // We do not need to emit any constants
        }

        /// <inheritdoc/>
        public void Merge(object builder)
        {
            // We do not need to perform any action
        }

        #endregion

        #region Methods

        /// <summary>
        /// Creates a branch builder to wire masks and build branches.
        /// </summary>
        /// <param name="currentBlock">The current block.</param>
        protected BranchBuilder CreateBranchBuilder(BasicBlock currentBlock) =>
            new(this, currentBlock);

        /// <summary>
        /// Resets the block mask for the given block to no lanes at all.
        /// </summary>
        protected void TryResetBlockLanes(BasicBlock basicBlock)
        {
            if (masks.NeedsToRefreshMask(basicBlock))
                DisableLanesOf(basicBlock);
        }

        /// <summary>
        /// Resets the block mask for the given block by disabling the lanes from the
        /// specified mask local.
        /// </summary>
        protected void DisableLanesOf(BasicBlock basicBlock)
        {
            Specializer.PushNoLanesMask32(Emitter);
            Emitter.Emit(LocalOperation.Store, GetBlockMask(basicBlock));
        }

        /// <summary>
        /// Resets the block mask for the given block by disabling the lanes from the
        /// specified mask local.
        /// </summary>
        protected void DisableSpecificLanes(ILLocal target)
        {
            Specializer.NegateMask32(Emitter);
            Emitter.Emit(LocalOperation.Load, target);
            Specializer.IntersectMask32(Emitter);
            Emitter.Emit(LocalOperation.Store, target);
        }

        /// <summary>
        /// Returns the block mask for the given basic block.
        /// </summary>
        /// <param name="block">The block to lookup.</param>
        /// <returns>The block mask to use.</returns>
        protected ILLocal GetBlockMask(BasicBlock block) => masks.GetBlockMask(block);

        /// <summary>
        /// Intersects the current mask with the mask on the top of the stack.
        /// </summary>
        private void IntersectWithMask(ILLocal current)
        {
            // Intersect with the current mask
            Emitter.Emit(LocalOperation.Load, current);
            Specializer.IntersectMask32(Emitter);
        }

        /// <summary>
        /// Unifies the target mask with the mask on the top of the stack and stores
        /// the result.
        /// </summary>
        private void UnifyWithMaskOf(BasicBlock target, bool keepOnStack = false)
        {
            var targetMask = GetBlockMask(target);
            Emitter.Emit(LocalOperation.Load, targetMask);
            Specializer.UnifyMask32(Emitter);
            if (keepOnStack)
                Emitter.Emit(OpCodes.Dup);
            Emitter.Emit(LocalOperation.Store, targetMask);
        }

#if DEBUG_VELOCITY
        private void DumpAllMasks(string source)
        {
            if (!string.IsNullOrWhiteSpace(source))
                Emitter.EmitWriteLine(source);
            masks.DumpAllMasks(Emitter, Specializer);
            VelocityTargetSpecializer.DebuggerBreak(Emitter);
        }
#endif

        /// <summary>
        /// Generates code for all blocks.
        /// </summary>
        protected void GenerateCodeInternal()
        {
#if DEBUG_VELOCITY
            Method.DumpToConsole();
#endif

            // Init all possible phi values
            foreach (var phiValue in phiBindings.PhiValues)
            {
                if (scalarLocals.TryGetValue(phiValue, out var scalar))
                    Emitter.LoadNull(scalar);
                if (locals.TryGetValue(phiValue, out var vector))
                    Emitter.LoadNull(vector);
            }

            // Locals for the values that leave their loops
            CollectLoopLiveOuts();

            // Elements at "an index + a constant"
            CollectIndexParts();

            // Init all allocations
            BindAllocations();

            // Disable all lanes
            masks.DisableAllLanes(Method, Emitter, Specializer);

            // Emit code for each block, every loop's body before its exits (see VelocityMasks.EmissionOrder)
            foreach (var block in masks.EmissionOrder)
            {
                // Mark the current label
                Emitter.MarkLabel(blockLookup[block]);

#if DEBUG_VELOCITY
                Console.WriteLine($"Generating code for: {block.ToReferenceString()}");
                Emitter.EmitWriteLine("Entering: " + block.ToReferenceString());
                DumpAllMasks("");
#endif

                bool canSkip = TryEmitJumpWithoutLanes(block, out var behind);

                // Generate code for all values
                currentBlock = block;
                BeginBlockLocals(block);
                int position = 0;
                foreach (var value in block)
                {
                    if (!TryGenerateUniform(value) && !TryGenerateLine(value))
                        this.GenerateCodeFor(value);
                    ReleaseBlockLocals(position++);
                }

                // Reset all intermediate phis
                intermediatePhis.Clear();
                intermediateScalars.Clear();

                // Build terminator
                this.GenerateCodeFor(block.Terminator.AsNotNull());
                if (canSkip)
                    Emitter.MarkLabel(behind);
            }
            currentBlock = null;
        }

        /// <summary>
        /// Finds the values defined in a loop and used after it. A value of the loop
        /// body is one warp-wide local that every iteration overwrites, for every lane:
        /// a lane that has left the loop is masked off in the next iterations, and a
        /// masked load gives it nothing, so a use after the loop read what a LATER
        /// iteration left there (SpawnDev.Codecs Vp9FrameEntropyKernel batch: the end
        /// of block bit of a frame whose block ended first was coded with the
        /// probability loaded for a later coefficient). Such a value gets a second
        /// local, merged with the lanes that leave on every exit edge (loop-closed
        /// values), and the blocks after the loop read that one.
        /// </summary>
        private void CollectLoopLiveOuts()
        {
            foreach (var block in Method.Blocks)
            {
                if (!masks.TryGetLoop(block, out var loop))
                    continue;
                foreach (var entry in block)
                {
                    var value = entry.Value;
                    if (value.Type.IsVoidType || !IsUsedOutside(value, loop))
                        continue;
                    var local = DeclareVectorizedTemporary(value.Type);
                    loopExitValues.Add(value, (loop, local));
                    if (!loopLiveOuts.TryGetValue(loop, out var values))
                        loopLiveOuts.Add(loop, values = new List<Value>());
                    values.Add(value);
                }
            }
        }

        private static bool IsUsedOutside(
            Value value,
            Loops<IR.Analyses.TraversalOrders.ReversePostOrder, IR.Analyses.ControlFlowDirection.Forwards>.Node loop)
        {
            foreach (var use in value.Uses)
            {
                var user = use.Target;
                // A phi argument is read on its edge, in the block it comes from
                var block = user is PhiValue phi ? phi.Sources[use.Index] : user.BasicBlock;
                if (block != null && !loop.Contains(block))
                    return true;
            }
            return false;
        }

        /// <summary>
        /// On an edge from <paramref name="source"/> to <paramref name="target"/>:
        /// merges the values of every loop the edge leaves into their exit locals, for
        /// the lanes taking the edge (the mask <paramref name="passMask"/> pushes).
        /// </summary>
        internal void CaptureLoopExitValues(
            BasicBlock source,
            BasicBlock target,
            Action passMask)
        {
            if (loopLiveOuts.Count == 0 || !masks.TryGetLoop(source, out var loop))
                return;
            for (var exited = loop;
                exited != null && !exited.Contains(target);
                exited = exited.Parent)
            {
                if (!loopLiveOuts.TryGetValue(exited, out var values))
                    continue;
                foreach (var value in values)
                {
                    // Not emitted on the way to this edge: it does not dominate it
                    if (!locals.TryGetValue(value, out var current))
                        continue;
                    var exitLocal = loopExitValues[value].Local;
                    var merged = EmitMerge(value,
                        () =>
                        {
                            Emitter.Emit(LocalOperation.Load, exitLocal);
                            return exitLocal.VariableType;
                        },
                        () =>
                        {
                            Emitter.Emit(LocalOperation.Load, current);
                            return current.VariableType;
                        },
                        passMask,
                        _ => exitLocal);
                    if (!merged.HasValue)
                        Emitter.Emit(LocalOperation.Store, exitLocal);
                }
            }
        }

        /// <summary>
        /// Binds all shared and local memory allocations.
        /// </summary>
        private void BindAllocations()
        {
            // Bind shared allocations
            foreach (var allocation in Allocas.SharedAllocations)
            {
                Specializer.GetSharedMemoryFromPool(
                    Emitter,
                    TypeGenerator.GetLinearizedScalarType(allocation.ElementType),
                    allocation.ArraySize);
                Store(allocation.Alloca);
            }

            // Bind dynamic shared memory allocations (we can treat the separately from
            // static allocations, as this will also be the case for all other
            // accelerator types in the future
            foreach (var allocation in Allocas.DynamicSharedAllocations)
            {
                Specializer.GetDynamicSharedMemory(Emitter);
                Store(allocation.Alloca);
            }

            // Bind local allocations
            foreach (var allocation in Allocas.LocalAllocations)
            {
                // Get unified pointer which needs further adjustments
                int lengthInBytesPerThread =
                    allocation.ElementType.Size * allocation.ArraySize;

                // Compute allocation stride per thread:
                // offset[laneIdx] = laneIdx * lengthInBytes
                Emitter.EmitConstant(lengthInBytesPerThread);
                Specializer.ConvertScalarTo32(Emitter, VelocityWarpOperationMode.U);
                Specializer.LoadLaneIndexVector32(Emitter);
                Specializer.BinaryOperation32(
                    Emitter,
                    BinaryArithmeticKind.Mul,
                    VelocityWarpOperationMode.U);
                Specializer.Convert32To64(Emitter, VelocityWarpOperationMode.U);

                // Get a unified base pointer for all threads in all lanes
                Specializer.GetUnifiedLocalMemoryFromPool(
                    Emitter,
                    lengthInBytesPerThread);

                // Adjust local base pointer to refer to the right memory region
                Specializer.BinaryOperation64(
                    Emitter,
                    BinaryArithmeticKind.Add,
                    VelocityWarpOperationMode.U);

                Store(allocation.Alloca);
            }
        }

        /// <summary>
        /// Binds all phi values of the current block flowing through an edge to the
        /// target block. Note that the current mask instance is assumed to be pushed
        /// onto the evaluation stack.
        /// </summary>
        private void BindPhis(
            PhiBindings.PhiBindingCollection bindings,
            BasicBlock target,
            Action passMask)
        {
            foreach (var (phiValue, value) in bindings)
            {
                // Reject phis not flowing to the target edge
                if (phiValue.BasicBlock != target)
                    continue;

                // The same argument for all lanes
                if (shapes.IsUniform(phiValue))
                {
                    BindUniformPhi(
                        phiValue,
                        value,
                        bindings.IsIntermediate(phiValue),
                        passMask);
                    continue;
                }

                // Check for an intermediate phi value
                if (bindings.IsIntermediate(phiValue))
                {
                    // Declare a new intermediate local variable
                    var intermediateLocal = DeclareVectorizedTemporary(phiValue.PhiType);
                    intermediatePhis.Add(phiValue, intermediateLocal);

                    // Move this phi value into a temporary register for reuse
                    Load(phiValue);
                    Emitter.Emit(LocalOperation.Store, intermediateLocal);
                }

                // Determine the source value from which we need to copy from
                var sourceLocal = intermediatePhis
                    .TryGetValue(value, out var tempLocal)
                    ? tempLocal
                    : GetLocal(value);

                // Move contents while merging our information (into the phi's own
                // local, not its exit local)
                var phiLocal = locals[phiValue];
                if (IsDeadInOtherLanes(target))
                {
                    Emitter.Emit(LocalOperation.Load, sourceLocal);
                    Emitter.Emit(LocalOperation.Store, phiLocal);
                    continue;
                }
                var intermediateTempLocal = EmitMerge(phiValue,
                    () =>
                    {
                        Emitter.Emit(LocalOperation.Load, phiLocal);
                        return phiLocal.VariableType;
                    },
                    () =>
                    {
                        Emitter.Emit(LocalOperation.Load, sourceLocal);
                        return sourceLocal.VariableType;
                    },
                    passMask,
                    _ => phiLocal);
                // Store the value to the phi local explicitly
                if (!intermediateTempLocal.HasValue)
                    Emitter.Emit(LocalOperation.Store, phiLocal);

#if DEBUG_VELOCITY
                // Dump phi locals
                string phiReference = $"Phi {phiValue.ToReferenceString()}: ";
                if (phiValue.Type is PrimitiveType)
                {
                    Emitter.Emit(LocalOperation.Load, phiLocal);
                    if (phiValue.BasicValueType.IsTreatedAs32Bit())
                        Specializer.DumpWarp32(Emitter, phiReference);
                    else
                        Specializer.DumpWarp64(Emitter, phiReference);
                }
                else
                {
                    Emitter.EmitWriteLine($"{phiReference}: complex value type");
                }
#endif
            }
        }

        /// <summary>
        /// Returns true if no lane that does not take the edge from the current block to
        /// <paramref name="target"/> reads the old value of a phi of the target again: the
        /// phi can be assigned as a whole then, without a merge.
        /// </summary>
        /// <remarks>
        /// This holds for the header of a loop. Inside of the loop only its lanes read the
        /// phi, and behind the loop every lane reads the exit local, which got the lane's
        /// value when it left (CollectLoopLiveOuts).
        /// - Over the back edge come all lanes that are still in the loop, together: it has
        ///   one header and one latch. The others have left it. If some lanes leave from
        ///   the latch itself while others turn back, the ones that leave need the phi for
        ///   their own edge, so that one has to come first: an if branch does its true
        ///   edge first, and VelocityBlockScheduling makes that the exit.
        /// - No lane enters a loop before the last one has left it. If all of them enter
        ///   over one edge, nobody in the loop has a value yet. With a second edge the
        ///   lanes of the first one have.
        /// </remarks>
        private bool IsDeadInOtherLanes(BasicBlock target)
        {
            var source = currentBlock.AsNotNull();
            if (!masks.IsHeader(target, out var loop) ||
                VelocityLaneShapes.IsIrregular(loop))
            {
                return false;
            }
            if (loop.Contains(source))
            {
                return source.Successors.Length < 2 ||
                    source.Terminator is IfBranch branch &&
                    (branch.TrueTarget != target || shapes.IsUniformBranch(source));
            }
            int entries = 0;
            foreach (var predecessor in target.Predecessors)
            {
                if (!loop.Contains(predecessor))
                    ++entries;
            }
            return entries == 1;
        }

        /// <summary>
        /// Returns true if all lanes of the given block leave it over one edge, and the
        /// code of its other edges does not run.
        /// </summary>
        private bool LeavesAsAWhole(BasicBlock block) =>
            block.Successors.Length < 2 ||
            block.Terminator is IfBranch && shapes.IsUniformBranch(block);

        /// <summary>
        /// Loads a local variable that has been associated with the given value.
        /// </summary>
        /// <param name="value">The value to load.</param>
        /// <returns>The loaded variable.</returns>
        private ILLocal GetLocal(Value value)
        {
            // After its loop, a value of the loop is each lane's value at the time the
            // lane left (see CollectLoopLiveOuts)
            if (currentBlock != null &&
                loopExitValues.TryGetValue(value, out var exit) &&
                !exit.Loop.Contains(currentBlock))
            {
                return exit.Local;
            }
            if (locals.TryGetValue(value, out var local))
                return local;

            // A uniform value without a vector (see NeedsVector)
            value.Assert(value is PrimitiveValue || scalarLocals.ContainsKey(value));
            local = DeclareVectorizedTemporary(value.Type);
            LoadScalar(value);
            Broadcast(value);
            Emitter.Emit(LocalOperation.Store, local);
            return local;
        }

        /// <summary>
        /// Loads the given value onto the evaluation stack.
        /// </summary>
        /// <param name="value">The value to load.</param>
        public void Load(Value value)
        {
            var local = GetLocal(value);
            Emitter.Emit(LocalOperation.Load, local);
            // Note that we assume that all locals have already been converted to
            // their vector counterparts
        }

        /// <summary>
        /// Loads the given value onto the evaluation stack.
        /// </summary>
        /// <param name="value">The value to load.</param>
        /// <param name="type">The loaded managed type.</param>
        public void LoadVectorized(Value value, out Type type)
        {
            Load(value);
            type = GetVectorizedType(value.Type);
        }

        /// <summary>
        /// Loads a reference to the given value onto the evaluation stack.
        /// </summary>
        /// <param name="value">The value to load.</param>
        public void LoadRef(Value value)
        {
            // Load address of local variable
            var local = GetLocal(value);
            Emitter.Emit(LocalOperation.LoadAddress, local);
        }

        /// <summary>
        /// Loads a reference to the given value onto the evaluation stack.
        /// </summary>
        /// <param name="value">The value to load.</param>
        /// <param name="type">The loaded managed type.</param>
        public void LoadRefAndType(Value value, out Type type)
        {
            LoadRef(value);
            type = GetVectorizedType(value.Type);
        }

        /// <summary>
        /// Declares a new phi value.
        /// </summary>
        /// <param name="phiValue">The phi value to declare.</param>
        public void Declare(PhiValue phiValue)
        {
            if (EmitsScalar(phiValue))
            {
                scalarLocals.Add(
                    phiValue,
                    Emitter.DeclareLocal(GetScalarType(phiValue.PhiType).AsNotNull()));
                if (!NeedsVector(phiValue))
                    return;
            }
            var local = DeclareVectorizedTemporary(phiValue.PhiType);
            locals.Add(phiValue, local);
        }

        /// <summary>
        /// Declares a new vectorized temporary variable.
        /// </summary>
        /// <param name="typeNode">The type of the variable to allocate.</param>
        /// <returns>The allocated variable.</returns>
        public ILLocal DeclareVectorizedTemporary(TypeNode typeNode) =>
            Emitter.DeclareLocal(GetVectorizedType(typeNode));

        /// <summary>
        /// Stores the given value by popping its value from the evaluation stack.
        /// </summary>
        /// <param name="value">The value to store.</param>
        public void Store(Value value)
        {
            value.Assert(!locals.ContainsKey(value));
            if (!value.Uses.HasAny)
            {
                if (!value.Type.IsVoidType)
                    Emitter.Emit(OpCodes.Pop);
                return;
            }

            var local = DeclareValueLocal(value, GetVectorizedType(value.Type));
            locals.Add(value, local);
            Emitter.Emit(LocalOperation.Store, local);
        }

        /// <summary>
        /// Frees every shared local and finds, for each value of <paramref name="block"/>
        /// used only in it (no phi argument, no loop exit), the position of its last use.
        /// </summary>
        private void BeginBlockLocals(BasicBlock block)
        {
            foreach (var (type, pool) in blockLocalPool)
            {
                var free = freeBlockLocals[type];
                free.Clear();
                for (int i = pool.Count - 1; i >= 0; --i)
                    free.Push(pool[i]);
            }
            blockLocalLastUse.Clear();
            blockLocalReleases.Clear();
            blockLocalHolders.Clear();
            var positions = new Dictionary<Value, int>();
            int count = 0;
            foreach (var entry in block)
                positions[entry.Value] = count++;
            var terminator = block.Terminator;
            foreach (var entry in block)
            {
                var value = entry.Value;
                if (value.Type.IsVoidType || loopExitValues.ContainsKey(value))
                    continue;
                int last = -1;
                foreach (var use in value.Uses)
                {
                    var user = use.Target;
                    // A phi argument is read on an edge, and the phi lives on
                    if (user is PhiValue || user.BasicBlock != block)
                    {
                        last = -2;
                        break;
                    }
                    int at = user == terminator ? count : positions.TryGetValue(user, out var p) ? p : -2;
                    if (at == -2)
                    {
                        last = -2;
                        break;
                    }
                    last = Math.Max(last, at);
                }
                if (last >= 0 && indexBaseUsers.TryGetValue(value, out var addresses))
                {
                    foreach (var address in addresses)
                    {
                        if (!positions.TryGetValue(address, out int at))
                        {
                            last = -2;
                            break;
                        }
                        last = Math.Max(last, at);
                    }
                }
                if (last < 0)
                    continue;
                blockLocalLastUse.Add(value, last);
                if (!blockLocalReleases.TryGetValue(last, out var released))
                    blockLocalReleases.Add(last, released = new List<Value>());
                released.Add(value);
            }
        }

        /// <summary>Returns the shared locals of the values last used at
        /// <paramref name="position"/> of the current block.</summary>
        private void ReleaseBlockLocals(int position)
        {
            if (!blockLocalReleases.TryGetValue(position, out var released))
                return;
            foreach (var value in released)
            {
                if (scalarLocals.TryGetValue(value, out var scalar) &&
                    blockLocalHolders.Remove(scalar.Index))
                {
                    freeBlockLocals[scalar.VariableType].Push(scalar);
                }
                if (lines.TryGetValue(value, out var line) &&
                    blockLocalHolders.Remove(line.First.Index))
                {
                    freeBlockLocals[line.First.VariableType].Push(line.First);
                }
                // Not stored, or not holding a shared local (a local of its own, a shared
                // null, an alias of a value living past the block)
                if (!locals.TryGetValue(value, out var local) ||
                    !blockLocalHolders.TryGetValue(local.Index, out int holders))
                {
                    continue;
                }
                if (holders > 1)
                {
                    blockLocalHolders[local.Index] = holders - 1;
                    continue;
                }
                blockLocalHolders.Remove(local.Index);
                freeBlockLocals[local.VariableType].Push(local);
            }
        }

        /// <summary>
        /// The local of a value: a free shared local of the current block when every use
        /// of the value is in its own block (<see cref="BeginBlockLocals"/>), otherwise a
        /// local of its own.
        /// </summary>
        private ILLocal DeclareValueLocal(Value value, Type type)
        {
            if (currentBlock == null || value.BasicBlock != currentBlock ||
                !blockLocalLastUse.ContainsKey(value))
            {
                return Emitter.DeclareLocal(type);
            }
            if (!blockLocalPool.TryGetValue(type, out var pool))
            {
                blockLocalPool.Add(type, pool = new List<ILLocal>());
                freeBlockLocals.Add(type, new Stack<ILLocal>());
            }
            var free = freeBlockLocals[type];
            ILLocal local;
            if (free.Count > 0)
                local = free.Pop();
            else
            {
                local = Emitter.DeclareLocal(type);
                pool.Add(local);
            }
            blockLocalHolders[local.Index] = 1;
            return local;
        }

        /// <summary>
        /// Aliases the given value with the specified local.
        /// </summary>
        /// <param name="value">The value to register an alias for.</param>
        /// <param name="local">The local variable alias.</param>
        public void Alias(Value value, ILLocal local)
        {
            value.Assert(!locals.ContainsKey(value));
            locals.Add(value, local);
            // An alias of a shared local holds it too: freed after the last holder's last
            // use in the block, or never again when the alias lives past the block
            if (blockLocalHolders.TryGetValue(local.Index, out int holders))
            {
                if (currentBlock != null && value.BasicBlock == currentBlock &&
                    blockLocalLastUse.ContainsKey(value))
                {
                    blockLocalHolders[local.Index] = holders + 1;
                }
                else
                {
                    blockLocalHolders.Remove(local.Index);
                    blockLocalPool[local.VariableType].Remove(local);
                }
            }
        }

        /// <summary>
        /// Loads the vectorized managed type that corresponds to the given IR type.
        /// </summary>
        /// <param name="type">The IR type to convert</param>
        /// <returns>The vectorized managed type.</returns>
        private Type GetVectorizedType(TypeNode type) =>
            TypeGenerator.GetVectorizedType(type);

        #endregion
    }
}
