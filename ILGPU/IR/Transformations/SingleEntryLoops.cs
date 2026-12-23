// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: SingleEntryLoops.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Gives every loop with several entries (a goto into a loop) a single one: all jumps
    /// to an entry go to a new header, which branches to the entry they meant.
    /// </summary>
    /// <remarks>
    /// The values that cross blocks become local variables first, as the new header is not
    /// dominated by what dominated the entries; <see cref="SSAConstruction"/> makes values of
    /// them again. Kernels without such a loop stay as they are.
    /// </remarks>
    public sealed class SingleEntryLoops : UnorderedTransformation
    {
        #region Nested Types

        private static readonly BasicBlock.Comparer BlockComparer = new();

        /// <summary>
        /// Remaps one target block to another.
        /// </summary>
        private readonly struct TargetRemapper(BasicBlock source, BasicBlock target) :
            TerminatorValue.ITargetRemapper
        {
            public readonly bool CanRemap(in ReadOnlySpan<BasicBlock> blocks) =>
                blocks.Contains(source, BlockComparer);

            public readonly BasicBlock Remap(BasicBlock block) =>
                block == source ? target : block;
        }

        #endregion

        #region Loops

        private static ReadOnlySpan<BasicBlock> GetTargets(BasicBlock block) =>
            block.Terminator.AsNotNull().Targets;

        /// <summary>
        /// Returns all blocks that can be reached, by their current terminators.
        /// </summary>
        private static List<BasicBlock> FindBlocks(BasicBlock entry)
        {
            var blocks = new List<BasicBlock> { entry };
            var found = new HashSet<BasicBlock>(BlockComparer) { entry };
            for (int i = 0; i < blocks.Count; ++i)
            {
                foreach (var target in GetTargets(blocks[i]))
                {
                    if (found.Add(target))
                        blocks.Add(target);
                }
            }
            return blocks;
        }

        /// <summary>
        /// Returns the outermost loops of the given blocks: their strongly connected
        /// components with at least one edge.
        /// </summary>
        private static List<List<BasicBlock>> FindLoops(List<BasicBlock> blocks)
        {
            var loops = new List<List<BasicBlock>>();
            var members = new HashSet<BasicBlock>(blocks, BlockComparer);
            var numbers = new Dictionary<BasicBlock, int>(BlockComparer);
            var lowest = new Dictionary<BasicBlock, int>(BlockComparer);
            var open = new List<BasicBlock>();
            var isOpen = new HashSet<BasicBlock>(BlockComparer);
            var path = new Stack<(BasicBlock Block, int Next)>();

            void Enter(BasicBlock block)
            {
                numbers[block] = lowest[block] = numbers.Count;
                open.Add(block);
                isOpen.Add(block);
                path.Push((block, 0));
            }

            foreach (var root in blocks)
            {
                if (numbers.ContainsKey(root))
                    continue;
                Enter(root);
                while (path.Count > 0)
                {
                    var (block, next) = path.Pop();
                    var targets = GetTargets(block);
                    if (next < targets.Length)
                    {
                        path.Push((block, next + 1));
                        var target = targets[next];
                        if (!members.Contains(target))
                            continue;
                        if (!numbers.TryGetValue(target, out int number))
                            Enter(target);
                        else if (isOpen.Contains(target))
                            lowest[block] = Math.Min(lowest[block], number);
                        continue;
                    }
                    if (path.Count > 0)
                    {
                        var parent = path.Peek().Block;
                        lowest[parent] = Math.Min(lowest[parent], lowest[block]);
                    }
                    if (lowest[block] != numbers[block])
                        continue;
                    int first = open.LastIndexOf(block);
                    var loop = open.GetRange(first, open.Count - first);
                    open.RemoveRange(first, open.Count - first);
                    isOpen.ExceptWith(loop);
                    if (loop.Count > 1 || GetTargets(block).Contains(block, BlockComparer))
                        loops.Add(loop);
                }
            }
            return loops;
        }

        /// <summary>
        /// Returns the blocks of a loop that are entered from outside.
        /// </summary>
        private static List<BasicBlock> FindEntries(
            List<BasicBlock> loop,
            List<BasicBlock> allBlocks)
        {
            var members = new HashSet<BasicBlock>(loop, BlockComparer);
            var entered = new HashSet<BasicBlock>(BlockComparer);
            foreach (var block in allBlocks)
            {
                if (members.Contains(block))
                    continue;
                foreach (var target in GetTargets(block))
                {
                    if (members.Contains(target))
                        entered.Add(target);
                }
            }
            return loop.FindAll(entered.Contains);
        }

        /// <summary>
        /// Returns true if one of the loops within the given blocks has several entries.
        /// </summary>
        private static bool HasSeveralEntries(
            List<BasicBlock> blocks,
            List<BasicBlock> allBlocks)
        {
            foreach (var loop in FindLoops(blocks))
            {
                var entries = FindEntries(loop, allBlocks);
                if (entries.Count > 1)
                    return true;
                loop.RemoveAll(entries.Contains);
                if (HasSeveralEntries(loop, allBlocks))
                    return true;
            }
            return false;
        }

        #endregion

        #region Variables

        /// <summary>
        /// Moves all phis and all values that are used in another block than their own
        /// into local variables.
        /// </summary>
        private static void UseVariables(
            Method.Builder builder,
            List<BasicBlock> blocks)
        {
            var entry = builder.EntryBlockBuilder;
            Value CreateVariable(Value value)
            {
                entry.SetupInsertPositionToStart();
                return entry.CreateAlloca(
                    value.Location,
                    value.Type,
                    MemoryAddressSpace.Local);
            }

            // Every predecessor stores the argument of a phi, the phi becomes a load
            foreach (var block in blocks)
            {
                var phis = new List<PhiValue>();
                foreach (Value value in block)
                {
                    if (value is PhiValue phi)
                        phis.Add(phi);
                }
                foreach (var phi in phis)
                {
                    var variable = CreateVariable(phi);
                    for (int i = 0, e = phi.Nodes.Length; i < e; ++i)
                    {
                        var source = builder[phi.Sources[i]];
                        source.SetupInsertPositionToEnd();
                        source.CreateStore(phi.Location, variable, phi.Nodes[i]);
                    }
                    var target = builder[block];
                    target.SetupInsertPositionToStart();
                    Value load = target.CreateLoad(phi.Location, variable);
                    phi.Replace(load);
                    target.Remove(phi);
                }
            }

            foreach (var block in blocks)
            {
                var values = new List<Value>();
                foreach (Value value in block)
                {
                    if (!value.Type.IsVoidType && value is not Alloca && value is not PhiValue)
                        values.Add(value);
                }
                foreach (var value in values)
                {
                    var uses = new List<Use>();
                    foreach (var use in value.Uses)
                    {
                        if (use.Target.BasicBlock != block)
                            uses.Add(use);
                    }
                    if (uses.Count < 1)
                        continue;

                    // A constant stays one: each block gets its own
                    var constant = value as PrimitiveValue;
                    Value? variable = null;
                    if (constant is null)
                    {
                        variable = CreateVariable(value);
                        var source = builder[block];
                        source.SetupInsertPosition(value);
                        ++source.InsertPosition;
                        source.CreateStore(value.Location, variable, value);
                    }
                    var copies = new Dictionary<BasicBlock, Value>(BlockComparer);
                    foreach (var use in uses)
                    {
                        var target = use.Target.BasicBlock;
                        if (!copies.TryGetValue(target, out var copy))
                        {
                            var targetBuilder = builder[target];
                            targetBuilder.SetupInsertPositionToStart();
                            copy = constant is null
                                ? targetBuilder.CreateLoad(value.Location, variable.AsNotNull())
                                : targetBuilder.CreatePrimitiveValue(
                                    value.Location,
                                    constant.BasicValueType,
                                    constant.RawValue);
                            copies.Add(target, copy);
                        }
                        use.Target.ReplaceOperand(use.Index, copy);
                    }
                }
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Gives the loop of the given blocks a single entry and returns the blocks of the
        /// loop without its entry.
        /// </summary>
        private static List<BasicBlock> CreateSingleEntry(
            Method.Builder builder,
            List<BasicBlock> loop,
            List<BasicBlock> entries,
            List<BasicBlock> allBlocks)
        {
            var location = entries[0].Terminator.AsNotNull().Location;
            var entryBuilder = builder.EntryBlockBuilder;
            entryBuilder.SetupInsertPositionToStart();
            Value number = entryBuilder.CreateAlloca(
                location,
                entryBuilder.GetPrimitiveType(BasicValueType.Int32),
                MemoryAddressSpace.Local);

            var members = new HashSet<BasicBlock>(loop, BlockComparer);
            var body = new List<BasicBlock>(loop);
            var header = builder.CreateBasicBlock(location, entries[0].Name + "_entry");

            // A block for each entry sets its number, one for the jumps from outside and one
            // for those of the loop (a shared one would be an entry again)
            for (int i = 0; i < entries.Count; ++i)
            {
                foreach (bool inside in new[] { false, true })
                {
                    BasicBlock.Builder? jump = null;
                    foreach (var block in allBlocks)
                    {
                        if (members.Contains(block) != inside ||
                            !GetTargets(block).Contains(entries[i], BlockComparer))
                        {
                            continue;
                        }
                        if (jump is null)
                        {
                            jump = builder.CreateBasicBlock(location, entries[i].Name + "_jump");
                            jump.CreateStore(
                                location,
                                number,
                                jump.CreatePrimitiveValue(location, i));
                            jump.CreateBranch(location, header.BasicBlock);
                        }
                        block.Terminator.AsNotNull().RemapTargets(
                            builder[block],
                            new TargetRemapper(entries[i], jump.BasicBlock));
                    }
                    if (inside && jump is not null)
                        body.Add(jump.BasicBlock);
                }
            }

            // The header and a chain of blocks behind it compare the number
            var current = header;
            for (int i = 0; i < entries.Count - 1; ++i)
            {
                var next = i < entries.Count - 2
                    ? builder.CreateBasicBlock(location, entries[i + 1].Name + "_select")
                    : null;
                current.CreateIfBranch(
                    location,
                    current.CreateCompare(
                        location,
                        current.CreateLoad(location, number),
                        current.CreatePrimitiveValue(location, i),
                        CompareKind.Equal),
                    entries[i],
                    next?.BasicBlock ?? entries[i + 1]);
                if (next is null)
                    break;
                body.Add(next.BasicBlock);
                current = next;
            }
            return body;
        }

        private static void CreateSingleEntries(
            Method.Builder builder,
            List<BasicBlock> blocks)
        {
            foreach (var loop in FindLoops(blocks))
            {
                var allBlocks = FindBlocks(builder.EntryBlock);
                var entries = FindEntries(loop, allBlocks);
                var body = entries.Count > 1
                    ? CreateSingleEntry(builder, loop, entries, allBlocks)
                    : loop.FindAll(block => block != entries[0]);
                CreateSingleEntries(builder, body);
            }
        }

        /// <summary>
        /// Applies the pass, and the SSA construction if there was such a loop.
        /// </summary>
        public override void Transform(in MethodCollection methods)
        {
            bool needed = false;
            foreach (var method in methods)
            {
                var blocks = FindBlocks(method.EntryBlock);
                needed |= HasSeveralEntries(blocks, blocks);
            }
            if (!needed)
                return;

            base.Transform(methods);
            new SSAConstruction().Transform(methods);
        }

        /// <summary>
        /// Applies the pass to a method that has a loop with several entries.
        /// </summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var blocks = FindBlocks(builder.EntryBlock);
            if (!HasSeveralEntries(blocks, blocks))
                return false;

            builder.AcceptControlFlowUpdates(accept: true);
            UseVariables(builder, blocks);
            CreateSingleEntries(builder, blocks);
            return true;
        }

        #endregion
    }
}
