// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityLaneShapes.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Analyses.ControlFlowDirection;
using ILGPU.IR.Analyses.TraversalOrders;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using Loop = ILGPU.IR.Analyses.Loops<
    ILGPU.IR.Analyses.TraversalOrders.ReversePostOrder,
    ILGPU.IR.Analyses.ControlFlowDirection.Forwards>.Node;

namespace ILGPU.Backends.Velocity.Analyses
{
    /// <summary>
    /// Finds the values that are the same in every lane of a warp (uniform values) and the branches that all active lanes
    /// take the same way (see Plans/velocity-uniform-values-2026-12-27.md).
    /// </summary>
    /// <remarks>
    /// Starts with every value uniform and removes the ones that can differ, until nothing changes, so that a loop counter
    /// (a phi of itself) comes out uniform. A value can differ between the lanes because
    /// - its definition says so (a thread index, an atomic, a shuffle, memory of the thread's own),
    /// - one of its operands differs,
    /// - it is a phi, and a branch the lanes take different ways decides which argument a lane gets,
    /// - it is used after a loop it was computed in: lanes can leave a loop in different iterations.
    /// "The same" is meant for the lanes that are active in the block. It relies on the lanes of a loop being in the same
    /// iteration, which VelocityLoopLatches (one latch) and SingleEntryLoops (one header) provide; a loop without that
    /// form has no uniform value here.
    /// </remarks>
    sealed class VelocityLaneShapes
    {
        #region Instance

        private readonly HashSet<Value> varying = new();
        private readonly HashSet<BasicBlock> divergentBranches = new(new BasicBlock.Comparer());
        private readonly Stack<Value> pending = new();
        private readonly Loops<ReversePostOrder, Forwards> loops;
        private readonly List<BasicBlock> order = new();

        /// <summary>
        /// Analyzes a method.
        /// </summary>
        /// <param name="blocks">The blocks of the method.</param>
        /// <param name="loops">The loops of the method.</param>
        /// <param name="isUniformParameter">
        /// Tells for each parameter whether every lane gets the same value.
        /// </param>
        public VelocityLaneShapes(
            BasicBlockCollection<ReversePostOrder, Forwards> blocks,
            Loops<ReversePostOrder, Forwards> loops,
            Predicate<Parameter> isUniformParameter)
        {
            this.loops = loops;
            foreach (var block in blocks)
                order.Add(block);
            foreach (var parameter in blocks.Method.Parameters)
            {
                if (!isUniformParameter(parameter))
                    MarkVarying(parameter);
            }
            foreach (var block in order)
            {
                bool hasLoop = loops.TryGetLoops(block, out var loop);
                bool irregular = hasLoop && IsIrregular(loop.AsNotNull());
                foreach (var entry in block)
                {
                    var value = entry.Value;
                    if (irregular || IsVaryingByDefinition(value))
                        MarkVarying(value);
                    if (hasLoop)
                        MarkUsersOutside(value, loop.AsNotNull());
                }
                if (irregular)
                    MarkDivergent(block);
            }
            while (pending.Count > 0)
            {
                foreach (var use in pending.Pop().Uses)
                    MarkUser(use.Target);
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Returns true if all active lanes have the same value (within the innermost loop of the value).
        /// </summary>
        public bool IsUniform(Value value) => !varying.Contains(value);

        /// <summary>
        /// Returns true if all active lanes leave the given block through the same edge.
        /// </summary>
        public bool IsUniformBranch(BasicBlock block) => !divergentBranches.Contains(block);

        /// <summary>
        /// A loop whose lanes can be in different iterations, also when only a loop around it is one.
        /// </summary>
        private static bool IsIrregular(Loop loop)
        {
            for (var current = loop; current != null; current = current.Parent)
            {
                if (current.BackEdges.Length != 1 || current.Headers.Length != 1)
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Returns true if the lanes can have different values although all operands are uniform. Only the operations listed
        /// here can be uniform: everything new is varying until it is known not to be.
        /// </summary>
        private static bool IsVaryingByDefinition(Value value) =>
            value switch
            {
                PrimitiveValue _ => false,
                NullValue _ => false,
                PhiValue _ => false,
                UnaryArithmeticValue _ => false,
                BinaryArithmeticValue _ => false,
                TernaryArithmeticValue _ => false,
                CompareValue _ => false,
                ConvertValue _ => false,
                Predicate _ => false,
                FloatAsIntCast _ => false,
                IntAsFloatCast _ => false,
                IntAsPointerCast _ => false,
                PointerAsIntCast _ => false,
                PointerCast _ => false,
                AddressSpaceCast _ => false,
                LoadElementAddress _ => false,
                LoadFieldAddress _ => false,
                AlignTo _ => false,
                AsAligned _ => false,
                // (SetField merges under the block's mask: the other lanes keep the old field)
                StructureValue _ => false,
                GetField _ => false,
                GridIndexValue _ => false,
                GridDimensionValue _ => false,
                GroupDimensionValue _ => false,
                WarpSizeValue _ => false,
                // The memory of a group is one address, the memory of a thread one for each lane
                Alloca alloca => alloca.AddressSpace != MemoryAddressSpace.Shared,
                // All lanes read at the same moment
                Load load => !CanBeUniform(load),
                _ => true,
            };

        /// <summary>
        /// The types a load of one address for all lanes is implemented for.
        /// </summary>
        private static bool CanBeUniform(Load load) =>
            load.Type is PointerType ||
            load.Type is PrimitiveType type && !type.BasicValueType.IsPackedNibble();

        private void MarkVarying(Value value)
        {
            if (varying.Add(value))
                pending.Push(value);
        }

        private void MarkUser(Value user)
        {
            if (user is TerminatorValue)
            {
                if (user is ConditionalBranch)
                    MarkDivergent(user.BasicBlock);
            }
            else
            {
                MarkVarying(user);
            }
        }

        /// <summary>
        /// Marks what uses a value of a loop after the loop. The use of a phi argument is on its edge.
        /// </summary>
        private void MarkUsersOutside(Value value, Loop loop)
        {
            foreach (var use in value.Uses)
            {
                var user = use.Target;
                var block = user is PhiValue phi ? phi.Sources[use.Index] : user.BasicBlock;
                if (block != null && !loop.Contains(block))
                    MarkUser(user);
            }
        }

        private void MarkPhis(BasicBlock block)
        {
            foreach (var entry in block)
            {
                if (entry.Value is PhiValue phi)
                    MarkVarying(phi);
            }
        }

        /// <summary>
        /// The lanes leave the given block through different edges: the phis of every block where the paths from there meet
        /// are varying.
        /// </summary>
        /// <remarks>
        /// Every successor starts with itself as label, a block takes over the label of its predecessors, and a block that is
        /// reached with two labels is a join: it is its own label from there on. Behind the block where all paths have met
        /// there is only its label left, so the walk marks nothing more. A loop header reached over its back edge with one
        /// label is no join: the lanes that are still in the loop come there together.
        /// </remarks>
        private void MarkDivergent(BasicBlock source)
        {
            if (!divergentBranches.Add(source) || source.Successors.Length < 2)
                return;
            var labels = new Dictionary<BasicBlock, BasicBlock>(new BasicBlock.Comparer());

            // The label the lanes from source have on an edge (null: not reached from there)
            BasicBlock? LabelOf(BasicBlock from, BasicBlock to) =>
                from == source ? to : labels.TryGetValue(from, out var label) ? label : null;

            bool changed = true;
            while (changed)
            {
                changed = false;
                foreach (var block in order)
                {
                    if (block == source ||
                        labels.TryGetValue(block, out var old) && old == block && IsJoin(block))
                    {
                        continue;
                    }
                    BasicBlock? label = null;
                    foreach (var predecessor in block.Predecessors)
                    {
                        var incoming = LabelOf(predecessor, block);
                        if (incoming is null || incoming == label)
                            continue;
                        if (label is null)
                        {
                            label = incoming;
                            continue;
                        }
                        // A join stays one
                        joins.Add(block);
                        MarkPhis(block);
                        label = block;
                        break;
                    }
                    if (label is null || labels.TryGetValue(block, out var previous) && previous == label)
                        continue;
                    labels[block] = label;
                    changed = true;
                }
            }

            // The source itself is a header with phis when its loop consists of one block or begins with the branch
            BasicBlock? atSource = null;
            foreach (var predecessor in source.Predecessors)
            {
                var incoming = LabelOf(predecessor, source);
                if (incoming is null || incoming == atSource)
                    continue;
                if (atSource is null)
                    atSource = incoming;
                else
                    MarkPhis(source);
            }
            joins.Clear();

            // Lanes that do not meet before the next iteration leave the loop at different times: what a phi behind the loop
            // takes from it differs
            if (!loops.TryGetLoops(source, out var loop))
                return;
            for (Loop? current = loop; current != null; current = current.Parent)
            {
                BasicBlock? common = null;
                bool apart = false;
                foreach (var block in order)
                {
                    if (!current.Contains(block))
                        continue;
                    foreach (var successor in block.Successors)
                    {
                        if (current.Contains(successor) && successor != current.Headers[0])
                            continue;
                        var label = LabelOf(block, successor);
                        if (label is null)
                            continue;
                        apart |= common is not null && common != label;
                        common = label;
                    }
                }
                if (!apart)
                    continue;
                foreach (var exit in current.Exits)
                    MarkPhis(exit);
            }
        }

        private readonly HashSet<BasicBlock> joins = new(new BasicBlock.Comparer());

        private bool IsJoin(BasicBlock block) => joins.Contains(block);

        #endregion
    }
}
