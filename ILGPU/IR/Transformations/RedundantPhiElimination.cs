// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: RedundantPhiElimination.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Values;
using System;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Removes groups of phi values that only pass one value around: the phis of the group
    /// and that value are all their arguments.
    /// </summary>
    /// <remarks>
    /// The SSA construction removes a phi with a single argument. In a loop with two
    /// entries (a goto into a loop) that is not enough: the phis of the two entries are
    /// each other's arguments, so a value the loop never changes stays a variable. For a
    /// view that was fatal on WebGPU and WebGL, whose views cannot be variables.
    /// Algorithm 5 of "Simple and Efficient Construction of Static Single Assignment
    /// Form" (Braun et al., 2013), the paper the SSA construction is based on.
    /// </remarks>
    public sealed class RedundantPhiElimination : UnorderedTransformation
    {
        /// <summary>
        /// Applies the redundant-phi elimination.
        /// </summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var phis = new List<PhiValue>();
            foreach (var block in builder.SourceBlocks)
            {
                foreach (Value value in block)
                {
                    if (value is PhiValue phi)
                        phis.Add(phi);
                }
            }

            bool changed = false;
            var work = new Stack<List<PhiValue>>();
            if (phis.Count > 1)
                work.Push(phis);
            while (work.Count > 0)
            {
                foreach (var group in FindGroups(work.Pop()))
                    changed |= Process(builder, group, work);
            }
            return changed;
        }

        /// <summary>
        /// Replaces the group by the one value that comes from outside, if there is only
        /// one. Otherwise the phis without an argument from outside are looked at again.
        /// </summary>
        private static bool Process(
            Method.Builder builder,
            List<PhiValue> group,
            Stack<List<PhiValue>> work)
        {
            var members = new HashSet<Value>(group);
            var inner = new List<PhiValue>();
            Value? outside = null;
            bool several = false;
            foreach (var phi in group)
            {
                bool isInner = true;
                foreach (Value argument in phi.Nodes)
                {
                    if (members.Contains(argument))
                        continue;
                    isInner = false;
                    several |= outside != null && outside != argument;
                    outside = argument;
                }
                if (isInner)
                    inner.Add(phi);
            }

            if (several)
            {
                if (inner.Count > 1)
                    work.Push(inner);
                return false;
            }
            if (outside is null)
                return false;
            foreach (var phi in group)
            {
                if (phi.Type != outside.Type)
                    return false;
            }

            foreach (var phi in group)
            {
                phi.Replace(outside);
                builder[phi.BasicBlock].Remove(phi);
            }
            return true;
        }

        /// <summary>
        /// The strongly connected components of the given phis (an edge is an argument),
        /// each one after those its arguments are in. Tarjan's algorithm with an explicit
        /// stack: a large kernel would overflow the stack of a browser.
        /// </summary>
        private static List<List<PhiValue>> FindGroups(List<PhiValue> phis)
        {
            var groups = new List<List<PhiValue>>();
            var numbers = new Dictionary<PhiValue, int>(phis.Count);
            foreach (var phi in phis)
                numbers[phi] = -1;
            var lowest = new Dictionary<PhiValue, int>(phis.Count);
            var open = new List<PhiValue>();
            var isOpen = new HashSet<PhiValue>();
            var path = new Stack<(PhiValue Phi, int Next)>();

            void Enter(PhiValue phi)
            {
                numbers[phi] = lowest[phi] = lowest.Count;
                open.Add(phi);
                isOpen.Add(phi);
                path.Push((phi, 0));
            }

            foreach (var root in phis)
            {
                if (numbers[root] >= 0)
                    continue;
                Enter(root);
                while (path.Count > 0)
                {
                    var (phi, next) = path.Pop();
                    bool entered = false;
                    while (next < phi.Nodes.Length)
                    {
                        if (!(phi.Nodes[next++].Resolve() is PhiValue argument) ||
                            !numbers.TryGetValue(argument, out int number))
                        {
                            continue;
                        }
                        if (number < 0)
                        {
                            path.Push((phi, next));
                            Enter(argument);
                            entered = true;
                            break;
                        }
                        if (isOpen.Contains(argument))
                            lowest[phi] = Math.Min(lowest[phi], number);
                    }
                    if (entered)
                        continue;

                    if (lowest[phi] == numbers[phi])
                    {
                        int start = open.LastIndexOf(phi);
                        var group = open.GetRange(start, open.Count - start);
                        open.RemoveRange(start, open.Count - start);
                        isOpen.ExceptWith(group);
                        groups.Add(group);
                    }
                    if (path.Count > 0)
                    {
                        var parent = path.Peek().Phi;
                        lowest[parent] = Math.Min(lowest[parent], lowest[phi]);
                    }
                }
            }
            return groups;
        }
    }
}
