// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityActiveBlocks.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Analyses.ControlFlowDirection;
using ILGPU.IR.Analyses.TraversalOrders;
using ILGPU.IR.Values;
using System;
using System.Collections.Generic;
using Loop = ILGPU.IR.Analyses.Loops<
    ILGPU.IR.Analyses.TraversalOrders.ReversePostOrder,
    ILGPU.IR.Analyses.ControlFlowDirection.Forwards>.Node;

namespace ILGPU.Backends.Velocity.Analyses
{
    /// <summary>
    /// Finds the blocks whose code never runs without an active lane.
    /// </summary>
    /// <remarks>
    /// The code falls through from block to block, also through those no lane has come to, so in general a block has to ask
    /// before it reads memory for all lanes or jumps. There are two jumps only: back to the header of a loop, when lanes
    /// turn back, and to the block behind a loop, when no lane is left in it. Two properties of a block follow from that:
    /// - complete: all lanes that are in its innermost loop at that time are in the block. The header is (no lane enters
    ///   later, and all turn back together), and what follows it as long as the lanes that go another way leave the loop.
    ///   When none of them stays, the code jumps out of the loop and does not reach the next block.
    /// - active: the code runs only with lanes. The first block is not: a warp can lie outside of the extent of a kernel of
    ///   two dimensions, and it has to come to the barriers all the same; a function is called without lanes, too.
    /// Both are false where it is not known.
    /// </remarks>
    sealed class VelocityActiveBlocks
    {
        private readonly HashSet<BasicBlock> active = new(new BasicBlock.Comparer());
        private readonly HashSet<BasicBlock> complete = new(new BasicBlock.Comparer());

        /// <summary>
        /// Analyzes a method.
        /// </summary>
        /// <param name="order">The blocks in the order of their code.</param>
        /// <param name="loops">The loops of the method.</param>
        /// <param name="getFirstExit">
        /// Returns the block the code jumps to when no lane is left in a loop.
        /// </param>
        public VelocityActiveBlocks(
            IReadOnlyList<BasicBlock> order,
            Loops<ReversePostOrder, Forwards> loops,
            Func<Loop, BasicBlock> getFirstExit)
        {
            var headers = new Dictionary<BasicBlock, Loop>(new BasicBlock.Comparer());
            var exits = new Dictionary<BasicBlock, List<Loop>>(new BasicBlock.Comparer());
            var jumpTargets = new HashSet<BasicBlock>(new BasicBlock.Comparer());
            loops.ProcessLoops(loop =>
            {
                foreach (var header in loop.Headers)
                    headers[header] = loop;
                foreach (var exit in loop.Exits)
                {
                    if (!exits.TryGetValue(exit, out var left))
                        exits.Add(exit, left = new List<Loop>());
                    left.Add(loop);
                }
                if (loop.Exits.Length > 0)
                    jumpTargets.Add(getFirstExit(loop));
            });

            for (int i = 1; i < order.Count; ++i)
            {
                var block = order[i];
                var before = order[i - 1];
                loops.TryGetLoops(block, out var loop);
                if (loop != null && VelocityLaneShapes.IsIrregular(loop))
                    continue;

                if (headers.TryGetValue(block, out var own))
                {
                    complete.Add(block);
                    if (!jumpTargets.Contains(block) &&
                        GetEntry(own) == before && active.Contains(before))
                    {
                        active.Add(block);
                    }
                }
                else if (exits.TryGetValue(block, out var left))
                {
                    // The only way out of one loop: all lanes that went into it are here
                    if (left.Count != 1 || left[0].Exits.Length != 1 ||
                        left[0].Parent != loop ||
                        VelocityLaneShapes.IsIrregular(left[0]) ||
                        getFirstExit(left[0]) != block ||
                        !ComesOnlyFrom(block, left[0]))
                    {
                        continue;
                    }
                    if (active.Contains(left[0].Headers[0]))
                        active.Add(block);
                    if (GetEntry(left[0]) is BasicBlock entry &&
                        complete.Contains(entry))
                    {
                        complete.Add(block);
                    }
                }
                else if (block.Predecessors.Length == 1)
                {
                    var from = block.Predecessors[0];
                    bool isFollowing = from == before && !jumpTargets.Contains(block);
                    if (IsOnlySuccessor(from, block))
                    {
                        if (isFollowing && active.Contains(from))
                            active.Add(block);
                        if (complete.Contains(from))
                            complete.Add(block);
                    }
                    else if (loop != null && complete.Contains(from) &&
                        loops.TryGetLoops(from, out var source) && source == loop &&
                        from.Terminator is IfBranch &&
                        AllOthersLeave(from, block, loop))
                    {
                        complete.Add(block);
                        if (isFollowing)
                            active.Add(block);
                    }
                }
            }
        }

        /// <summary>
        /// Returns true if the code of the block never runs without an active lane.
        /// </summary>
        public bool IsActive(BasicBlock block) => active.Contains(block);

        /// <summary>
        /// Notes that the code of the block asks for its lanes itself and does not run without one.
        /// </summary>
        public void Enter(BasicBlock block) => active.Add(block);

        /// <summary>
        /// Returns true if all lanes that are in the innermost loop of the block are in
        /// the block when its code runs.
        /// </summary>
        public bool IsComplete(BasicBlock block) => complete.Contains(block);

        /// <summary>
        /// Returns the only block the loop is entered from, if it does nothing else.
        /// </summary>
        private static BasicBlock? GetEntry(Loop loop)
        {
            BasicBlock? entry = null;
            foreach (var predecessor in loop.Headers[0].Predecessors)
            {
                if (loop.Contains(predecessor))
                    continue;
                if (entry != null && entry != predecessor)
                    return null;
                entry = predecessor;
            }
            return entry != null && IsOnlySuccessor(entry, loop.Headers[0])
                ? entry
                : null;
        }

        private static bool ComesOnlyFrom(BasicBlock block, Loop loop)
        {
            foreach (var predecessor in block.Predecessors)
            {
                if (!loop.Contains(predecessor))
                    return false;
            }
            return true;
        }

        private static bool IsOnlySuccessor(BasicBlock from, BasicBlock block)
        {
            foreach (var successor in from.Successors)
            {
                if (successor != block)
                    return false;
            }
            return true;
        }

        private static bool AllOthersLeave(BasicBlock from, BasicBlock block, Loop loop)
        {
            foreach (var successor in from.Successors)
            {
                if (successor != block && loop.Contains(successor))
                    return false;
            }
            return true;
        }
    }
}
