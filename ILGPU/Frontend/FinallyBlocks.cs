// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FinallyBlocks.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;
using System.Reflection;

namespace ILGPU.Frontend
{
    /// <summary>
    /// Turns <c>try</c> with <c>finally</c> into plain branches.
    /// </summary>
    /// <remarks>
    /// C# compiles <c>using</c> and <c>foreach</c> with an enumerator that can be disposed
    /// of to such blocks. No exception runs through a kernel, so a finally block is code that
    /// runs on the way out of its try block: a leave instruction goes to the finally block,
    /// and the end of that goes where the leave instruction wanted to go. Each further leave
    /// instruction gets a copy of the block, which keeps the control flow simple.
    /// </remarks>
    static class FinallyBlocks
    {
        /// <summary>
        /// A part of the code: where it is, and where the code it is a copy of was in the
        /// method.
        /// </summary>
        private readonly record struct Part(int Start, int End, int Origin)
        {
            /// <summary>
            /// Returns the part of this one that comes from the given range of the method.
            /// </summary>
            public Part Intersect(int start, int end)
            {
                int origin = Math.Max(Origin, start);
                int originEnd = Math.Min(Origin + End - Start, end);
                return new Part(
                    Start + origin - Origin,
                    Start + originEnd - Origin,
                    origin);
            }
        }

        /// <summary>
        /// Replaces all finally blocks and the ways into and out of them.
        /// </summary>
        /// <param name="location">The location for error messages.</param>
        /// <param name="instructions">The instructions of a method.</param>
        /// <param name="clauses">Its blocks for exceptions.</param>
        /// <param name="codeSize">The size of its code in bytes.</param>
        public static void Replace(
            ILocation location,
            ImmutableArray<ILInstruction>.Builder instructions,
            IList<ExceptionHandlingClause> clauses,
            int codeSize)
        {
            if (clauses.Count < 1)
                return;
            foreach (var clause in clauses)
            {
                // Without exceptions the code in a catch block would never run, although
                // the same code does on the host
                if (clause.Flags != ExceptionHandlingClauseOptions.Finally)
                {
                    throw location.GetNotSupportedException(
                        ErrorMessages.NotSupportedCatchBlock);
                }
            }

            // Inner blocks come first: the end of an inner finally block can leave an outer
            // try block
            var parts = new List<Part>() { new Part(0, codeSize, 0) };
            foreach (var clause in clauses.OrderBy(GetSize))
                Replace(instructions, clause, parts);
        }

        /// <summary>
        /// Returns the size of a try block together with its finally block.
        /// </summary>
        private static int GetSize(ExceptionHandlingClause clause) =>
            Math.Max(
                clause.TryOffset + clause.TryLength,
                clause.HandlerOffset + clause.HandlerLength) -
            Math.Min(clause.TryOffset, clause.HandlerOffset);

        /// <summary>
        /// Replaces a single finally block.
        /// </summary>
        private static void Replace(
            ImmutableArray<ILInstruction>.Builder instructions,
            ExceptionHandlingClause clause,
            List<Part> parts)
        {
            int start = clause.HandlerOffset;
            int end = start + clause.HandlerLength;
            bool IsInTry(int offset)
            {
                int origin = Move(offset, parts, null);
                return origin >= clause.TryOffset &&
                    origin < clause.TryOffset + clause.TryLength;
            }

            // The instructions that leave the try block, and the finally block with all that
            // inner blocks have added to it
            var leaves = new List<int>();
            var block = new List<int>();
            for (int i = 0; i < instructions.Count; ++i)
            {
                var instruction = instructions[i];
                int origin = Move(instruction.Offset, parts, null);
                if (origin >= start && origin < end)
                    block.Add(i);
                else if (instruction.InstructionType == ILInstructionType.Leave &&
                    IsInTry(instruction.Offset) &&
                    !IsInTry(GetTarget(instruction)))
                {
                    leaves.Add(i);
                }
            }
            var blockParts = parts
                .Select(part => part.Intersect(start, end))
                .Where(part => part.Start < part.End)
                .ToList();

            // The copies come behind all other code
            for (int i = 1; i < leaves.Count; ++i)
            {
                int target = GetTarget(instructions[leaves[i]]);
                var copy = new List<Part>(blockParts.Count);
                int next = parts[^1].End;
                foreach (var part in blockParts)
                {
                    copy.Add(new Part(next, next + part.End - part.Start, part.Origin));
                    next += part.End - part.Start;
                }
                foreach (int index in block)
                    instructions.Add(Copy(instructions[index], blockParts, copy, target));
                parts.AddRange(copy);
                instructions[leaves[i]] =
                    CreateLeave(instructions[leaves[i]], Move(start, blockParts, copy));
            }

            // The first one takes the block itself
            if (leaves.Count > 0)
            {
                int target = GetTarget(instructions[leaves[0]]);
                foreach (int index in block)
                {
                    if (instructions[index].InstructionType == ILInstructionType.Endfinally)
                        instructions[index] = CreateLeave(instructions[index], target);
                }
                instructions[leaves[0]] = CreateLeave(instructions[leaves[0]], start);
            }
        }

        /// <summary>
        /// Returns the place of an offset in the copy of its part, or in the method if there
        /// is no copy.
        /// </summary>
        /// <returns>The offset itself if it is in none of the parts.</returns>
        private static int Move(int offset, List<Part> parts, List<Part>? copy)
        {
            for (int i = 0; i < parts.Count; ++i)
            {
                if (offset >= parts[i].Start && offset < parts[i].End)
                {
                    int target = copy is null ? parts[i].Origin : copy[i].Start;
                    return offset - parts[i].Start + target;
                }
            }
            return offset;
        }

        /// <summary>
        /// Returns the target of a leave instruction.
        /// </summary>
        private static int GetTarget(ILInstruction leave) =>
            leave.GetArgumentAs<ILInstructionBranchTargets>()[0];

        /// <summary>
        /// Creates a leave instruction in the place of another instruction.
        /// </summary>
        private static ILInstruction CreateLeave(ILInstruction original, int target) =>
            new ILInstruction(
                original.Offset,
                ILInstructionType.Leave,
                default,
                0,
                0,
                new ILInstructionBranchTargets(target),
                original.Location);

        /// <summary>
        /// Copies an instruction of a finally block.
        /// </summary>
        private static ILInstruction Copy(
            ILInstruction original,
            List<Part> parts,
            List<Part> copy,
            int target)
        {
            var type = original.InstructionType;
            object? argument = original.Argument;
            if (type == ILInstructionType.Endfinally)
            {
                type = ILInstructionType.Leave;
                argument = new ILInstructionBranchTargets(target);
            }
            else if (argument is ILInstructionBranchTargets targets)
            {
                var offsets = targets.GetTargetOffsets();
                var newOffsets = new int[offsets.Length];
                for (int i = 0; i < newOffsets.Length; ++i)
                    newOffsets[i] = Move(offsets[i], parts, copy);
                argument = new ILInstructionBranchTargets(newOffsets);
            }
            return new ILInstruction(
                Move(original.Offset, parts, copy),
                type,
                original.FlagsContext,
                original.PopCount,
                original.PushCount,
                argument,
                original.Location);
        }
    }
}
