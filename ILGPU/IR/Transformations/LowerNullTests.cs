// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: LowerNullTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Gives a pointer that can be null a bool beside it, which the tests for null read.
    /// </summary>
    /// <remarks>
    /// <code>
    /// int* best = null;
    /// for (int* p = start; p &lt; end; ++p)
    ///     if (best == null || *p &lt; *best) best = p;
    /// </code>
    /// Backends compare addresses as numbers, but the number 0 does not mean null
    /// everywhere: browsers count from the start of a buffer, CUDA from the start of the
    /// memory of a thread or a group, and AMD's null of such memory is not 0.
    /// </remarks>
    public sealed class LowerNullTests : UnorderedTransformation
    {
        /// <summary>
        /// Replaces the tests for null of pointers that null is assigned to.
        /// </summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var compares = new List<CompareValue>();
            foreach (var block in builder.SourceBlocks)
            {
                foreach (Value value in block)
                {
                    if (value is CompareValue compare &&
                        NullTests.GetTestedAddress(compare) is { } address &&
                        NullTests.ReachesNull(address))
                    {
                        compares.Add(compare);
                    }
                }
            }
            if (compares.Count < 1)
                return false;

            var tests = new NullTests(builder);
            foreach (var compare in compares)
                tests.Lower(compare, NullTests.GetTestedAddress(compare).AsNotNull());
            return true;
        }
    }

    /// <summary>
    /// Creates values that say whether an address is null.
    /// </summary>
    internal sealed class NullTests
    {
        /// <summary>An answer that is known, or the value that holds it.</summary>
        private readonly struct Answer
        {
            public Answer(bool known)
            {
                Known = known;
                Value = null;
            }

            public Answer(Value value)
            {
                Known = value is PrimitiveValue constant ? constant.Int1Value : null;
                Value = value;
            }

            public bool? Known { get; }
            public Value? Value { get; }

            public Value Realize(IRBuilder block, Location location) =>
                Known is { } known
                ? block.CreatePrimitiveValue(location, known)
                : Value.AsNotNull().Resolve();
        }

        private readonly Method.Builder builder;
        private readonly Dictionary<Value, Answer> answers =
            new Dictionary<Value, Answer>();
        private readonly Stack<(PhiValue.Builder Test, PhiValue Source)> pendingPhis =
            new Stack<(PhiValue.Builder, PhiValue)>();

        public NullTests(Method.Builder builder)
        {
            this.builder = builder;
        }

        #region Static

        /// <summary>
        /// Returns the address that a comparison tests for null, if it is one.
        /// </summary>
        public static Value? GetTestedAddress(CompareValue compare) =>
            compare.Right.IsPrimitive(0) &&
            compare.Left.Resolve() is PointerAsIntCast address
            ? address.Value.Resolve()
            : null;

        /// <summary>The addresses that decide whether the given one is null.</summary>
        private static IEnumerable<Value> GetSources(Value address)
        {
            switch (address)
            {
                case Predicate predicate:
                    yield return predicate.TrueValue.Resolve();
                    yield return predicate.FalseValue.Resolve();
                    break;
                case PhiValue phi:
                    for (int i = 0, e = phi.Nodes.Length; i < e; ++i)
                        yield return phi.Nodes[i].Resolve();
                    break;
                case PointerCast:
                case AddressSpaceCast:
                    yield return ((CastValue)address).Value.Resolve();
                    break;
                case LoadElementAddress element when element.Source.Type is PointerType:
                    yield return element.Source.Resolve();
                    break;
                case LoadFieldAddress field:
                    yield return field.Source.Resolve();
                    break;
            }
        }

        /// <summary>
        /// Returns all addresses the given one can come from, null included.
        /// </summary>
        private static IEnumerable<Value> GetOrigins(Value address)
        {
            var visited = new HashSet<Value> { address };
            var work = new Stack<Value>();
            work.Push(address);
            while (work.Count > 0)
            {
                var current = work.Pop();
                bool isOrigin = true;
                foreach (var source in GetSources(current))
                {
                    isOrigin = false;
                    if (visited.Add(source))
                        work.Push(source);
                }
                if (isOrigin)
                    yield return current;
            }
        }

        /// <summary>
        /// Returns true if null is one of the addresses the given one can come from.
        /// </summary>
        public static bool ReachesNull(Value address)
        {
            foreach (var origin in GetOrigins(address))
            {
                if (AddressComparison.IsNull(origin))
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Returns true if an address lies in memory, wherever it comes from.
        /// </summary>
        private static bool IsInMemory(Value address)
        {
            foreach (var origin in GetOrigins(address))
            {
                if (AddressComparison.TryCompareWithNull(origin, CompareKind.Equal) != false)
                    return false;
            }
            return true;
        }

        #endregion

        /// <summary>
        /// Replaces the comparison of an address with null.
        /// </summary>
        /// <param name="compare">The comparison: address, kind, null.</param>
        /// <param name="address">The address.</param>
        public void Lower(CompareValue compare, Value address)
        {
            var isNull = Create(address, compare);
            var block = builder[compare.BasicBlock];
            var location = compare.Location;
            Value result = compare.Kind switch
            {
                CompareKind.Equal or CompareKind.LessEqual => isNull,
                CompareKind.NotEqual or CompareKind.GreaterThan =>
                    block.CreateArithmetic(location, isNull, UnaryArithmeticKind.Not),
                _ => block.CreatePrimitiveValue(
                    location,
                    compare.Kind == CompareKind.GreaterEqual),
            };
            compare.Replace(result);
            block.Remove(compare);
        }

        /// <summary>
        /// Creates the value that says whether an address is null.
        /// </summary>
        /// <param name="address">The address.</param>
        /// <param name="user">
        /// The value that needs it. New values are inserted in front of it from now on.
        /// </param>
        public Value Create(Value address, Value user)
        {
            var answer = Create(address);
            var block = builder[user.BasicBlock];
            block.SetupInsertPosition(user);
            return answer.Realize(block, user.Location);
        }

        private Answer Create(Value address)
        {
            var result = Resolve(address.Resolve());
            while (pendingPhis.Count > 0)
            {
                var (test, source) = pendingPhis.Pop();
                for (int i = 0, e = source.Nodes.Length; i < e; ++i)
                {
                    var answer = Resolve(source.Nodes[i].Resolve());
                    var block = builder[source.Sources[i]];
                    int position = block.InsertPosition;
                    block.SetupInsertPositionToEnd();
                    test.AddArgument(
                        source.Sources[i],
                        answer.Realize(block, source.Location));
                    block.InsertPosition = position;
                }
                test.Seal();
            }
            return result;
        }

        /// <summary>
        /// Finds the answer for an address. Iterative: kernels are compiled in the browser,
        /// on a small stack.
        /// </summary>
        private Answer Resolve(Value root)
        {
            var work = new Stack<Value>();
            work.Push(root);
            while (work.Count > 0)
            {
                var address = work.Peek();
                if (answers.ContainsKey(address))
                {
                    work.Pop();
                    continue;
                }
                if (AddressComparison.IsNull(address))
                {
                    answers[address] = new Answer(true);
                }
                else if (!ReachesNull(address))
                {
                    answers[address] = TestMemory(address);
                }
                else if (address is PhiValue phi)
                {
                    // Known before its operands are: an address in a loop reaches itself
                    var block = builder[phi.BasicBlock];
                    var test = block.CreatePhi(
                        phi.Location,
                        block.GetPrimitiveType(BasicValueType.Int1));
                    answers[phi] = new Answer(test.PhiValue);
                    pendingPhis.Push((test, phi));
                }
                else
                {
                    bool complete = true;
                    foreach (var source in GetSources(address))
                    {
                        if (answers.ContainsKey(source))
                            continue;
                        work.Push(source);
                        complete = false;
                        break;
                    }
                    if (!complete)
                        continue;
                    answers[address] = Combine(address);
                }
                work.Pop();
            }
            return answers[root];
        }

        private Answer Combine(Value address)
        {
            var location = address.Location;
            switch (address)
            {
                case Predicate predicate:
                    var whenTrue = answers[predicate.TrueValue.Resolve()];
                    var whenFalse = answers[predicate.FalseValue.Resolve()];
                    if (whenTrue.Known is { } known && known == whenFalse.Known)
                        return new Answer(known);
                    var block = PositionAfter(address);
                    return new Answer(block.CreatePredicate(
                        location,
                        predicate.Condition,
                        whenTrue.Realize(block, location),
                        whenFalse.Realize(block, location)));

                // As in .NET, null moved by some bytes is not null
                case LoadFieldAddress field:
                    return field.StructureType.GetOffset(field.FieldSpan.Access) == 0
                        ? answers[field.Source.Resolve()]
                        : new Answer(false);
                case LoadElementAddress element:
                    var answer = answers[element.Source.Resolve()];
                    var offset = element.Offset.Resolve();
                    if (answer.Known == false || offset.IsPrimitive(0))
                        return answer;
                    if (offset is PrimitiveValue)
                        return new Answer(false);
                    block = PositionAfter(address);
                    return new Answer(block.CreateArithmetic(
                        location,
                        answer.Realize(block, location),
                        block.CreateCompare(
                            location,
                            offset,
                            block.CreatePrimitiveValue(location, offset.BasicValueType, 0),
                            CompareKind.Equal),
                        BinaryArithmeticKind.And));

                default:
                    return answers[((CastValue)address).Value.Resolve()];
            }
        }

        /// <summary>
        /// Tests an address that null is not assigned to: it lies in memory, or a method is
        /// given it and has to look.
        /// </summary>
        private Answer TestMemory(Value address)
        {
            if (IsInMemory(address))
                return new Answer(false);
            var block = PositionAfter(address);
            var location = address.Location;
            return new Answer(block.CreateCompare(
                location,
                block.CreatePointerAsIntCast(location, address, BasicValueType.Int64),
                block.CreatePrimitiveValue(location, 0L),
                CompareKind.Equal));
        }

        /// <summary>The block builder right after a value (after all phis for one).</summary>
        private BasicBlock.Builder PositionAfter(Value value)
        {
            if (value is Parameter)
            {
                var entry = builder.EntryBlockBuilder;
                entry.InsertPosition = 0;
                return entry;
            }
            var block = builder[value.BasicBlock];
            if (value is PhiValue)
            {
                int position = block.Count;
                foreach (var entry in block.BasicBlock)
                {
                    if (!(entry.DirectTarget is PhiValue))
                    {
                        position = entry.Index;
                        break;
                    }
                }
                block.InsertPosition = position;
            }
            else
            {
                block.SetupInsertPosition(value);
                block.InsertPosition = block.InsertPosition + 1;
            }
            return block;
        }
    }
}
