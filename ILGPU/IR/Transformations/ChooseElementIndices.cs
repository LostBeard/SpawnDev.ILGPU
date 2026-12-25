// ---------------------------------------------------------------------------------------
//                                    SpawnDev.ILGPU
//
// File: ChooseElementIndices.cs
//
// This file is part of the SpawnDev ILGPU fork and is distributed under the University of
// Illinois Open Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Types;
using ILGPU.IR.Values;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Chooses the index of an element at run time where a kernel chooses its address.
    /// </summary>
    /// <remarks>
    /// For backends whose language has no pointer variables (WebGPU, WebGL). In
    /// <c>ref var e = ref (c ? ref items[i] : ref items[j]);</c>, or with an <c>e = ref items[k];</c> in a loop, the
    /// address is a <see cref="Predicate"/> or a <see cref="PhiValue"/>. If everything it can be is an element of one
    /// view or array (or the same field of its elements), it becomes a predicate or phi of the indices and one
    /// <see cref="LoadElementAddress"/>. Sub-views of one view count as that view. An address that can lie in different
    /// buffers, or be that of a local variable, stays as it is: the backends refuse it.
    /// </remarks>
    public sealed class ChooseElementIndices : UnorderedTransformation
    {
        /// <summary>What an address refers to, without the index of the element.</summary>
        private readonly struct Target
        {
            public Target(Value element, Value index, Value source, FieldSpan? field)
            {
                Element = element;
                Index = index;
                Source = source;
                Field = field;
            }

            /// <summary>The address of the element.</summary>
            public Value Element { get; }

            /// <summary>The index of the element in <see cref="ElementSource"/>.</summary>
            public Value Index { get; }

            /// <summary>The view (or array) the element is addressed in.</summary>
            public Value ElementSource => Element[0].Resolve();

            /// <summary>The view all sub-views of <see cref="ElementSource"/> are parts of.</summary>
            public Value Source { get; }
            public FieldSpan? Field { get; }

            /// <summary>
            /// True if both are elements (or the same field of elements) of the same view. The view of a parameter that is a
            /// structure is read from it anew at every use.
            /// </summary>
            public bool Matches(in Target other) =>
                Field.Equals(other.Field) && (Source == other.Source
                || ParameterField(Source) is { } field && ParameterField(other.Source) is { } otherField
                    && field.ObjectValue.Resolve() == otherField.ObjectValue.Resolve()
                    && field.FieldSpan.Equals(otherField.FieldSpan));

            public static GetField? ParameterField(Value source) =>
                source is GetField field && field.ObjectValue.Resolve() is Parameter ? field : null;
        }

        /// <summary>True for an address that is chosen at run time.</summary>
        /// <param name="value">The value to check.</param>
        public static bool IsChosenAddress(Value value) =>
            value.Type is PointerType && (value is Predicate || value is PhiValue);

        private static Value StripCasts(Value value)
        {
            value = value.Resolve();
            while (value is AddressSpaceCast cast)
                value = cast.Value.Resolve();
            return value;
        }

        private static bool TryGetTarget(Value address, out Target target)
        {
            FieldSpan? field = null;
            if (address is LoadFieldAddress fieldAddress)
            {
                field = fieldAddress.FieldSpan;
                address = StripCasts(fieldAddress.Source);
            }
            target = default;
            switch (address)
            {
                case LoadElementAddress element:
                    var source = element.Source.Resolve();
                    while (source is SubViewValue subView)
                        source = subView.Source.Resolve();
                    target = new Target(element, element.Offset, source, field);
                    return true;
                // an array of the kernel (new T[..]) with one dimension
                case LoadArrayElementAddress element when element.Dimensions.Length == 1:
                    target = new Target(element, element.Dimensions[0], element.ArrayValue.Resolve(), field);
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        /// Finds what the address can be. False if that is not always an element of the same view.
        /// </summary>
        private static bool TryFindTargets(Value chosen, Dictionary<Value, Target> targets, out Target common)
        {
            common = default;
            bool found = false;
            var visited = new HashSet<Value> { chosen };
            var work = new Stack<Value>();
            work.Push(chosen);
            while (work.Count > 0)
            {
                var value = work.Pop();
                // the first operand of a predicate is its condition
                for (int i = value is Predicate ? 1 : 0; i < value.Nodes.Length; ++i)
                {
                    var operand = StripCasts(value[i]);
                    if (IsChosenAddress(operand))
                    {
                        if (visited.Add(operand))
                            work.Push(operand);
                        continue;
                    }
                    if (!TryGetTarget(operand, out var target) || found && !target.Matches(common))
                        return false;
                    targets[operand] = common = target;
                    found = true;
                }
            }
            return found;
        }

        /// <summary>Applies the transformation.</summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var chosen = new List<(Value Address, Target Target)>();
            var targets = new Dictionary<Value, Target>();
            foreach (var block in builder.SourceBlocks)
            {
                foreach (var entry in block)
                {
                    Value value = entry.Value;
                    if (IsChosenAddress(value) && TryFindTargets(value, targets, out var target))
                        chosen.Add((value, target));
                }
            }
            if (chosen.Count == 0)
                return false;

            // Every index first (nothing is replaced while positions are looked up), then the addresses
            var indices = new Indices(builder, targets);
            foreach (var (address, _) in chosen)
                indices.Create(address);
            indices.CompletePhis();

            var replacements = new List<(Value Address, Value Replacement)>();
            foreach (var (address, target) in chosen)
            {
                var index = indices[address];
                var blockBuilder = PositionAfter(builder, index is PhiValue ? address : Later(index, address));
                var location = address.Location;
                Value source = Target.ParameterField(target.Source) is { } field
                    ? blockBuilder.CreateGetField(location, field.ObjectValue, field.FieldSpan)
                    : target.Source;
                Value replacement;
                if (target.Element is LoadArrayElementAddress)
                {
                    var element = blockBuilder.CreateLoadArrayElementAddress(location, source);
                    element.Add(blockBuilder.CreateConvert(location, index, BasicValueType.Int32));
                    replacement = element.Seal();
                }
                else
                {
                    replacement = blockBuilder.CreateLoadElementAddress(location, source, index);
                }
                if (target.Field is { } span)
                    replacement = blockBuilder.CreateLoadFieldAddress(location, replacement, span);
                var space = ((PointerType)address.Type).AddressSpace;
                if (((PointerType)replacement.Type).AddressSpace != space)
                    replacement = blockBuilder.CreateAddressSpaceCast(location, replacement, space);
                replacements.Add((address, replacement));
            }
            foreach (var (address, replacement) in replacements)
            {
                address.Replace(replacement);
                builder[address.BasicBlock].Remove(address);
            }
            return true;
        }

        /// <summary>The index stands right behind the address it belongs to, if it is not a value from further up.</summary>
        private static Value Later(Value index, Value address)
        {
            if (index.BasicBlock != address.BasicBlock)
                return address;
            foreach (var entry in address.BasicBlock)
            {
                if (entry.DirectTarget == index)
                    return address;
                if (entry.DirectTarget == address)
                    return index;
            }
            return address;
        }

        /// <summary>The block builder positioned right after <paramref name="value"/> (after the phis for a phi).</summary>
        internal static BasicBlock.Builder PositionAfter(Method.Builder builder, Value value)
        {
            var blockBuilder = builder[value.BasicBlock];
            if (value is PhiValue)
            {
                int position = blockBuilder.Count;
                foreach (var entry in blockBuilder.BasicBlock)
                {
                    if (!(entry.DirectTarget is PhiValue))
                    {
                        position = entry.Index;
                        break;
                    }
                }
                blockBuilder.InsertPosition = position;
            }
            else
            {
                blockBuilder.SetupInsertPosition(value);
                blockBuilder.InsertPosition = blockBuilder.InsertPosition + 1;
            }
            return blockBuilder;
        }

        /// <summary>Builds the indices. Iterative: kernels are compiled in the browser, on a small stack.</summary>
        private sealed class Indices
        {
            private readonly Method.Builder builder;
            private readonly Dictionary<Value, Target> targets;
            private readonly Dictionary<Value, Value> indices = new Dictionary<Value, Value>();
            private readonly Stack<(PhiValue.Builder Index, PhiValue Source)> pendingPhis =
                new Stack<(PhiValue.Builder, PhiValue)>();
            private readonly BasicValueType type;

            public Indices(Method.Builder builder, Dictionary<Value, Target> targets)
            {
                this.builder = builder;
                this.targets = targets;
                // 32 bits if all indices have 32 bits: they are only added to a sub-view's offset, in 64 bits otherwise
                type = BasicValueType.Int32;
                foreach (var target in targets.Values)
                {
                    if (target.Index.BasicValueType != BasicValueType.Int32
                        || target.ElementSource is SubViewValue)
                    {
                        type = BasicValueType.Int64;
                    }
                }
            }

            public Value this[Value address] => indices[StripCasts(address)];

            /// <summary>Creates the index of <paramref name="root"/> and those it is chosen from.</summary>
            public void Create(Value root)
            {
                var work = new Stack<Value>();
                work.Push(StripCasts(root));
                while (work.Count > 0)
                {
                    var address = work.Peek();
                    if (indices.ContainsKey(address))
                    {
                        work.Pop();
                        continue;
                    }
                    if (address is PhiValue phi)
                    {
                        // registered before its operands exist: a loop-carried address reaches itself
                        var blockBuilder = builder[phi.BasicBlock];
                        var index = blockBuilder.CreatePhi(phi.Location, blockBuilder.GetPrimitiveType(type));
                        indices[address] = index.PhiValue;
                        pendingPhis.Push((index, phi));
                    }
                    else if (address is Predicate predicate)
                    {
                        var (whenTrue, whenFalse) = (StripCasts(predicate.TrueValue), StripCasts(predicate.FalseValue));
                        if (!indices.TryGetValue(whenTrue, out var trueIndex))
                        {
                            work.Push(whenTrue);
                            continue;
                        }
                        if (!indices.TryGetValue(whenFalse, out var falseIndex))
                        {
                            work.Push(whenFalse);
                            continue;
                        }
                        indices[address] = PositionAfter(builder, address).CreatePredicate(
                            address.Location,
                            predicate.Condition,
                            trueIndex,
                            falseIndex);
                    }
                    else
                    {
                        indices[address] = CreateElementIndex(address);
                    }
                    work.Pop();
                }
            }

            /// <summary>The index of an element in the view all sub-views are parts of, right behind its address.</summary>
            private Value CreateElementIndex(Value address)
            {
                var target = targets[address];
                var location = target.Element.Location;
                var blockBuilder = PositionAfter(builder, address);
                Value index = blockBuilder.CreateConvert(location, target.Index, type);
                // a constant has no place of its own: one that is visible wherever the address is
                if (index is PrimitiveValue constant)
                {
                    index = type == BasicValueType.Int32
                        ? blockBuilder.CreatePrimitiveValue(location, constant.Int32Value)
                        : blockBuilder.CreatePrimitiveValue(location, constant.Int64Value);
                }
                var source = target.ElementSource;
                while (source is SubViewValue subView)
                {
                    index = blockBuilder.CreateArithmetic(
                        location,
                        index,
                        blockBuilder.CreateConvert(location, subView.Offset, type),
                        BinaryArithmeticKind.Add);
                    source = subView.Source.Resolve();
                }
                return index;
            }

            /// <summary>Gives every phi its operands (which can create further indices and phis).</summary>
            public void CompletePhis()
            {
                while (pendingPhis.Count > 0)
                {
                    var (index, source) = pendingPhis.Pop();
                    for (int i = 0, e = source.Nodes.Length; i < e; ++i)
                    {
                        Create(source.Nodes[i]);
                        index.AddArgument(source.Sources[i], this[source.Nodes[i]]);
                    }
                    index.Seal();
                }
            }
        }
    }
}
