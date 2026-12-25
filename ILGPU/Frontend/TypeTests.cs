// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: TypeTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Reflection;
using System.Runtime.CompilerServices;

namespace ILGPU.Frontend
{
    /// <summary>
    /// Decides the type tests of generic code while a kernel is compiled.
    /// </summary>
    /// <remarks>
    /// Generic code asks for its type with <c>typeof(T) == typeof(int)</c> or
    /// <c>value is int</c>, above all the generic numbers of .NET
    /// (<c>T.CreateChecked(x)</c>). The answer is known here, as T is. The branches for all
    /// other types are removed before any code is generated for them: they use types that
    /// kernels do not have.
    /// </remarks>
    static class TypeTests
    {
        /// <summary>
        /// Replaces type tests by their results and removes the code that never runs.
        /// </summary>
        /// <param name="instructions">The instructions of a method.</param>
        public static void Fold(ImmutableArray<ILInstruction>.Builder instructions)
        {
            HashSet<int>? targets = null;
            bool folded = false;
            for (int i = 0; i < instructions.Count; ++i)
            {
                if (!MayStartTest(instructions[i]))
                    continue;
                targets ??= FindTargets(instructions);
                if (TryEvaluate(instructions, targets, i, out int length, out bool result))
                {
                    Replace(instructions, targets, i, length, result);
                    folded = true;
                }
            }
            if (folded)
                RemoveDeadCode(instructions);
        }

        /// <summary>
        /// Returns true if a test may start with the given instruction.
        /// </summary>
        private static bool MayStartTest(ILInstruction instruction) =>
            instruction.InstructionType == ILInstructionType.LdToken &&
            instruction.Argument is Type ||
            instruction.InstructionType == ILInstructionType.Box ||
            instruction.InstructionType == ILInstructionType.Call &&
            instruction.Argument is MethodInfo method &&
            (IsReferenceTest(method) || IsHardwareTest(method));

        /// <summary>
        /// Returns true for a test whether a type holds references: no type of a kernel does.
        /// </summary>
        private static bool IsReferenceTest(MethodInfo method) =>
            method.DeclaringType == typeof(RuntimeHelpers) &&
            method.Name == nameof(RuntimeHelpers.IsReferenceOrContainsReferences);

        /// <summary>
        /// Returns true for a test whether the processor has certain vector instructions.
        /// </summary>
        private static bool IsHardwareTest(MethodInfo method) =>
            method.IsStatic &&
            (method.Name == "get_IsSupported" || method.Name == "get_IsHardwareAccelerated") &&
            method.ReturnType == typeof(bool) &&
            method.DeclaringType is { } type &&
            type.Assembly == typeof(object).Assembly &&
            (type.Namespace == "System.Numerics" ||
            type.Namespace is { } name &&
            name.StartsWith("System.Runtime.Intrinsics", StringComparison.Ordinal));

        /// <summary>
        /// Collects all offsets to which the method jumps.
        /// </summary>
        private static HashSet<int> FindTargets(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            var targets = new HashSet<int>();
            foreach (var instruction in instructions)
            {
                if (instruction.Argument is ILInstructionBranchTargets branch)
                {
                    foreach (int offset in branch.GetTargetOffsets())
                        targets.Add(offset);
                }
            }
            return targets;
        }

        /// <summary>
        /// Tries to evaluate the test that starts with the given instruction.
        /// </summary>
        private static bool TryEvaluate(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int start,
            out int length,
            out bool result)
        {
            result = false;
            length = 1;
            var first = instructions[start];
            if (first.InstructionType == ILInstructionType.Call)
                return true;

            // Returns the instruction at the given distance if nothing jumps to it
            ILInstruction? Next(int distance) =>
                start + distance < instructions.Count &&
                !targets.Contains(instructions[start + distance].Offset) &&
                instructions[start + distance].Flags is ILInstructionFlags.None or
                    ILInstructionFlags.Unsigned
                ? instructions[start + distance]
                : null;
            static bool Calls(ILInstruction? instruction, string name) =>
                instruction is { IsCall: true, Argument: MethodInfo method } &&
                method.DeclaringType == typeof(Type) && method.Name == name;

            if (first.InstructionType == ILInstructionType.LdToken)
            {
                var type = first.GetArgumentAs<Type>();
                if (!Calls(Next(1), nameof(Type.GetTypeFromHandle)))
                    return false;
                length = 3;
                if (Calls(Next(2), "get_IsValueType"))
                    result = type.IsValueType;
                else if (Calls(Next(2), "get_IsEnum"))
                    result = type.IsEnum;
                else if (Calls(Next(2), "get_IsPrimitive"))
                    result = type.IsPrimitive;
                else if (Next(2) is
                    {
                        InstructionType: ILInstructionType.LdToken,
                        Argument: Type other
                    } &&
                    Calls(Next(3), nameof(Type.GetTypeFromHandle)))
                {
                    length = 5;
                    if (Calls(Next(4), "op_Equality"))
                        result = type == other;
                    else if (Calls(Next(4), "op_Inequality"))
                        result = type != other;
                    else
                        return false;
                }
                else
                {
                    return false;
                }
                return true;
            }

            // A boxed value: is it an object of the given type, is it null?
            var boxed = first.GetArgumentAs<Type>();
            if (!boxed.IsValueType || Nullable.GetUnderlyingType(boxed) != null)
                return false;
            bool isObject = true;
            if (Next(1) is
                {
                    InstructionType: ILInstructionType.Isinst,
                    Argument: Type wanted
                })
            {
                isObject = wanted.IsAssignableFrom(boxed);
                length = 2;
            }
            if (Next(length) is { InstructionType: ILInstructionType.Ldnull })
            {
                var compare = Next(length + 1);
                if (compare is { InstructionType: ILInstructionType.Ceq })
                    result = !isObject;
                else if (compare is { InstructionType: ILInstructionType.Cgt })
                    result = isObject;
                else
                    return false;
                length += 2;
                return true;
            }
            result = isObject;
            return Next(length) is
            {
                InstructionType: ILInstructionType.Brtrue or ILInstructionType.Brfalse
            };
        }

        /// <summary>
        /// Replaces a test by its result, together with the branch behind it.
        /// </summary>
        private static void Replace(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int start,
            int length,
            bool result)
        {
            // A test of a boxed value takes this value from the stack
            instructions[start] =
                instructions[start].InstructionType == ILInstructionType.Box
                ? Create(instructions[start], ILInstructionType.Pop, 1, 0)
                : Create(instructions[start], ILInstructionType.Nop, 0, 0);
            for (int i = start + 1; i < start + length; ++i)
                instructions[i] = Create(instructions[i], ILInstructionType.Nop, 0, 0);

            int end = start + length;
            if (end < instructions.Count &&
                !targets.Contains(instructions[end].Offset) &&
                instructions[end] is
                {
                    InstructionType: ILInstructionType.Brtrue or ILInstructionType.Brfalse
                } branch)
            {
                instructions[end] = CreateBranch(branch, result);
            }
            else
            {
                // The last instruction of the test loads the result
                int last = end - 1;
                instructions[last] = Create(
                    instructions[last],
                    ILInstructionType.LdI4,
                    0,
                    1,
                    result ? 1 : 0);
                ReplaceBranchOnVariable(instructions, targets, end, result);
            }
        }

        /// <summary>
        /// Debug builds keep the result of a test in a variable and read it back for the
        /// branch: the branch is known as well.
        /// </summary>
        private static void ReplaceBranchOnVariable(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int start,
            bool result)
        {
            if (start + 2 >= instructions.Count ||
                instructions[start].InstructionType != ILInstructionType.Stloc ||
                instructions[start + 1].InstructionType != ILInstructionType.Ldloc ||
                !Equals(instructions[start].Argument, instructions[start + 1].Argument))
            {
                return;
            }
            for (int i = start; i < start + 3; ++i)
            {
                if (targets.Contains(instructions[i].Offset))
                    return;
            }
            var branch = instructions[start + 2];
            if (branch.InstructionType != ILInstructionType.Brtrue &&
                branch.InstructionType != ILInstructionType.Brfalse)
            {
                return;
            }
            instructions[start + 1] =
                Create(instructions[start + 1], ILInstructionType.Nop, 0, 0);
            instructions[start + 2] = CreateBranch(branch, result);
        }

        /// <summary>
        /// Creates the unconditional branch that a conditional one is.
        /// </summary>
        private static ILInstruction CreateBranch(ILInstruction branch, bool condition)
        {
            bool taken = condition == (branch.InstructionType == ILInstructionType.Brtrue);
            int target = branch.GetArgumentAs<ILInstructionBranchTargets>()[taken ? 0 : 1];
            return Create(
                branch,
                ILInstructionType.Br,
                0,
                0,
                new ILInstructionBranchTargets(target));
        }

        /// <summary>
        /// Creates an instruction in the place of another one.
        /// </summary>
        private static ILInstruction Create(
            ILInstruction original,
            ILInstructionType type,
            ushort popCount,
            ushort pushCount,
            object? argument = null) =>
            new ILInstruction(
                original.Offset,
                type,
                default,
                popCount,
                pushCount,
                argument,
                original.Location);

        /// <summary>
        /// Removes all instructions that cannot be reached any more.
        /// </summary>
        private static void RemoveDeadCode(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            var indices = new OffsetMapping(new Dictionary<int, int>());
            for (int i = 0; i < instructions.Count; ++i)
            {
                indices.Index = i;
                instructions[i].ForEachOffset(indices);
            }

            var reached = new bool[instructions.Count];
            var toVisit = new Stack<int>();
            toVisit.Push(0);
            while (toVisit.Count > 0)
            {
                for (int i = toVisit.Pop(); i < instructions.Count && !reached[i]; ++i)
                {
                    reached[i] = true;
                    var instruction = instructions[i];
                    if (!instruction.IsTerminator)
                        continue;
                    if (instruction.Argument is ILInstructionBranchTargets branch)
                    {
                        foreach (int offset in branch.GetTargetOffsets())
                            toVisit.Push(indices.Indices[offset]);
                    }
                    break;
                }
            }

            for (int i = 0; i < instructions.Count; ++i)
            {
                if (!reached[i])
                    instructions[i] = Create(instructions[i], ILInstructionType.Nop, 0, 0);
            }
        }

        /// <summary>
        /// Maps the offsets of instructions, including their prefixes, to their indices.
        /// </summary>
        private struct OffsetMapping : IILInstructionOffsetOperation
        {
            public OffsetMapping(Dictionary<int, int> indices)
            {
                Indices = indices;
                Index = 0;
            }

            /// <summary>
            /// The index of each offset.
            /// </summary>
            public Dictionary<int, int> Indices { get; }

            /// <summary>
            /// The index of the current instruction.
            /// </summary>
            public int Index { get; set; }

            /// <summary>
            /// Adds an offset of the current instruction.
            /// </summary>
            public readonly void Apply(ILInstruction instruction, int offset) =>
                Indices[offset] = Index;
        }
    }
}
