// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: MergeChosenArrays.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Analyses;
using ILGPU.IR.Analyses.ControlFlowDirection;
using ILGPU.IR.Analyses.TraversalOrders;
using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Puts arrays a kernel chooses between at run time into one array.
    /// </summary>
    /// <remarks>
    /// For backends whose language has no pointer variables (WebGPU, WebGL). After
    /// <c>var t = a; a = b; b = t;</c> in a loop, or in <c>(c ? a : b)[i]</c>, the array is a
    /// <see cref="PhiValue"/> or a <see cref="Predicate"/>. The arrays it can be become the
    /// parts of one array, and the start of the part is chosen instead. They need one
    /// dimension, the same constant length, and to be created once (not in a loop). All
    /// others stay as they are: the backends refuse them.
    /// </remarks>
    public sealed class MergeChosenArrays : UnorderedTransformation
    {
        /// <summary>True for an array that is chosen at run time.</summary>
        /// <param name="value">The value to check.</param>
        public static bool IsChosenArray(Value value) =>
            value.Type is ArrayType && (value is Predicate || value is PhiValue);

        /// <summary>All chosen arrays of one type, and the arrays they can be.</summary>
        private sealed class Group
        {
            public List<Value> Chosen { get; } = new List<Value>();
            public List<NewArray> Parts { get; } = new List<NewArray>();
            public int Length { get; private set; } = -1;

            /// <summary>Finds the parts. False if this group has to stay as it is.</summary>
            public bool TryFindParts(Loops<ReversePostOrder, Forwards> loops)
            {
                foreach (var chosen in Chosen)
                {
                    // the first operand of a predicate is its condition
                    for (int i = chosen is Predicate ? 1 : 0; i < chosen.Nodes.Length; ++i)
                    {
                        var operand = chosen[i].Resolve();
                        if (IsChosenArray(operand))
                            continue;
                        if (!(operand is NewArray array) || !TryAddPart(array, loops))
                            return false;
                    }
                }
                foreach (var chosen in Chosen)
                {
                    if (!HasKnownUses(chosen))
                        return false;
                }
                foreach (var part in Parts)
                {
                    if (!HasKnownUses(part))
                        return false;
                }
                return Length > 0 && (long)Length * Parts.Count <= int.MaxValue;
            }

            private bool TryAddPart(
                NewArray array,
                Loops<ReversePostOrder, Forwards> loops)
            {
                if (Parts.Contains(array))
                    return true;
                if (array.Count != 1 ||
                    !(array[0].Resolve() is PrimitiveValue length) ||
                    Length >= 0 && Length != length.Int32Value)
                {
                    return false;
                }
                foreach (var loop in loops)
                {
                    if (loop.Contains(array.BasicBlock))
                        return false;
                }
                Length = length.Int32Value;
                Parts.Add(array);
                return true;
            }

            private static bool HasKnownUses(Value array)
            {
                foreach (Value use in array.Uses)
                {
                    if (!(use is LoadArrayElementAddress) &&
                        !(use is GetArrayLength) &&
                        !IsChosenArray(use))
                    {
                        return false;
                    }
                }
                return true;
            }
        }

        /// <summary>Applies the transformation.</summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var groups = new Dictionary<TypeNode, Group>();
            foreach (var block in builder.SourceBlocks)
            {
                foreach (var entry in block)
                {
                    Value value = entry.Value;
                    if (!IsChosenArray(value))
                        continue;
                    if (!groups.TryGetValue(value.Type, out var group))
                        groups.Add(value.Type, group = new Group());
                    group.Chosen.Add(value);
                }
            }
            if (groups.Count < 1)
                return false;

            var loops = builder.SourceBlocks.CreateCFG().CreateLoops();
            bool changed = false;
            foreach (var group in groups.Values)
            {
                if (group.TryFindParts(loops))
                {
                    Merge(builder, group);
                    changed = true;
                }
            }
            return changed;
        }

        /// <summary>Merges the arrays of a group.</summary>
        private static void Merge(Method.Builder builder, Group group)
        {
            // The array and the starts of its parts at the very beginning: seen everywhere
            var location = group.Parts[0].Location;
            var entryBuilder = builder.EntryBlockBuilder;
            entryBuilder.SetupInsertPositionToStart();
            var arrayBuilder = entryBuilder.CreateNewArray(location, group.Parts[0].Type);
            arrayBuilder.Add(entryBuilder.CreatePrimitiveValue(
                location,
                group.Length * group.Parts.Count));
            Value merged = arrayBuilder.Seal();
            var starts = new Dictionary<Value, Value>();
            for (int i = 0; i < group.Parts.Count; ++i)
            {
                starts[group.Parts[i]] =
                    entryBuilder.CreatePrimitiveValue(location, group.Length * i);
            }

            // The chosen starts: phis first, they can depend on each other
            var phis = new List<(PhiValue Source, PhiValue.Builder Start)>();
            var predicates = new List<Predicate>();
            foreach (var chosen in group.Chosen)
            {
                if (chosen is PhiValue phi)
                {
                    var blockBuilder = builder[phi.BasicBlock];
                    var start = blockBuilder.CreatePhi(
                        phi.Location,
                        blockBuilder.GetPrimitiveType(BasicValueType.Int32));
                    phis.Add((phi, start));
                    starts[phi] = start.PhiValue;
                }
                else
                {
                    predicates.Add((Predicate)chosen);
                }
            }
            while (predicates.Count > 0)
            {
                predicates.RemoveAll(predicate =>
                {
                    if (!starts.TryGetValue(predicate.TrueValue.Resolve(), out var whenTrue) ||
                        !starts.TryGetValue(predicate.FalseValue.Resolve(), out var whenFalse))
                    {
                        return false;
                    }
                    var blockBuilder = builder[predicate.BasicBlock];
                    blockBuilder.SetupInsertPosition(predicate);
                    starts[predicate] = blockBuilder.CreatePredicate(
                        predicate.Location,
                        predicate.Condition,
                        whenTrue,
                        whenFalse);
                    return true;
                });
            }
            foreach (var (source, start) in phis)
            {
                for (int i = 0, e = source.Nodes.Length; i < e; ++i)
                    start.AddArgument(source.Sources[i], starts[source.Nodes[i].Resolve()]);
                start.Seal();
            }

            // The elements
            var arrays = new List<Value>(group.Chosen);
            arrays.AddRange(group.Parts);
            foreach (var array in arrays)
            {
                var uses = new List<Value>();
                foreach (Value use in array.Uses)
                {
                    if (use is LoadArrayElementAddress || use is GetArrayLength)
                        uses.Add(use);
                }
                foreach (var use in uses)
                {
                    var blockBuilder = builder[use.BasicBlock];
                    blockBuilder.SetupInsertPosition(use);
                    Value replacement;
                    if (use is LoadArrayElementAddress element)
                    {
                        var address = blockBuilder.CreateLoadArrayElementAddress(
                            use.Location,
                            merged);
                        address.Add(blockBuilder.CreateArithmetic(
                            use.Location,
                            starts[array],
                            blockBuilder.CreateConvert(
                                use.Location,
                                element.Dimensions[0],
                                BasicValueType.Int32),
                            BinaryArithmeticKind.Add));
                        replacement = address.Seal();
                    }
                    else
                    {
                        replacement = blockBuilder.CreatePrimitiveValue(
                            use.Location,
                            group.Length);
                    }
                    use.Replace(replacement);
                    blockBuilder.Remove(use);
                }
            }
            foreach (var array in arrays)
                array.Replace(merged);
            foreach (var array in arrays)
                builder[array.BasicBlock].Remove(array);
        }
    }
}
