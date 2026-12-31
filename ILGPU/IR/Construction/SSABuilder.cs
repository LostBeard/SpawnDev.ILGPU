// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: SSABuilder.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Util;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;
using BlockCollection = ILGPU.IR.BasicBlockCollection<
    ILGPU.IR.Analyses.TraversalOrders.ReversePostOrder,
    ILGPU.IR.Analyses.ControlFlowDirection.Forwards>;

namespace ILGPU.IR.Construction
{
    /// <summary>
    /// Constructs IR nodes that are in SSA form.
    /// </summary>
    /// <typeparam name="TVariable">The variable type.</typeparam>
    /// <remarks>Members of this class are not thread safe.</remarks>
    public sealed class SSABuilder<TVariable>
        where TVariable : IEquatable<TVariable>
    {
        #region Nested Types

        /// <summary>
        /// A successor or predecessor enumerator.
        /// </summary>
        public struct Enumerator : IEnumerator<BasicBlock>
        {
            private readonly HashSet<ValueContainer> set;
            private HashSet<ValueContainer>.Enumerator enumerator;

            /// <summary>
            /// Constructs a new enumerator.
            /// </summary>
            /// <param name="values">The values to enumerate.</param>
            internal Enumerator(HashSet<ValueContainer> values)
            {
                set = values;
                enumerator = default;
                Reset();
            }

            /// <summary>
            /// Returns the current value.
            /// </summary>
            public BasicBlock Current => enumerator.Current.Block;

            /// <summary cref="IEnumerator.Current"/>
            object IEnumerator.Current => Current;

            /// <summary cref="IDisposable.Dispose"/>
            public void Dispose() => enumerator.Dispose();

            /// <summary cref="IEnumerator.MoveNext"/>
            public bool MoveNext() => enumerator.MoveNext();

            /// <summary cref="IEnumerator.Reset"/>
            public void Reset() => enumerator = set.GetEnumerator();
        }

        /// <summary>
        /// Provides marker values.
        /// </summary>
        internal ref struct MarkerProvider
        {
            /// <summary>
            /// Constructs a new marker provider.
            /// </summary>
            /// <param name="markerValue">The current marker value.</param>
            public MarkerProvider(int markerValue)
            {
                MarkerValue = markerValue;
            }

            /// <summary>
            /// Returns the current marker value.
            /// </summary>
            public int MarkerValue { get; private set; }

            /// <summary>
            /// Creates a new marker value.
            /// </summary>
            /// <returns>The created marker value.</returns>
            public int CreateMarker() => ++MarkerValue;

            /// <summary>
            /// Applies the internal marker value to the given target.
            /// </summary>
            /// <param name="targetMarkerValue">
            /// The target marker value reference.
            /// </param>
            public void Apply(ref int targetMarkerValue) =>
                targetMarkerValue = MarkerValue;
        }

        /// <summary>
        /// Represents a basic block during cps construction.
        /// </summary>
        internal sealed class ValueContainer
        {
            #region Nested Types

            /// <summary>
            /// Represents an incomplete phi parameter that has to be
            /// completed by adding its required operands later on.
            /// </summary>
            private readonly struct IncompletePhi
            {
                /// <summary>
                /// Constructs an incomplete phi.
                /// </summary>
                /// <param name="variableRef">The referenced variable.</param>
                /// <param name="phiBuilder">The phi builder.</param>
                public IncompletePhi(
                    TVariable variableRef,
                    PhiValue.Builder phiBuilder)
                {
                    VariableRef = variableRef;
                    PhiBuilder = phiBuilder;
                }

                /// <summary>
                /// Returns the associated variable ref.
                /// </summary>
                public TVariable VariableRef { get; }

                /// <summary>
                /// Returns the associated phi builder.
                /// </summary>
                public PhiValue.Builder PhiBuilder { get; }

                /// <summary>
                /// Returns the type of the underlying phi node.
                /// </summary>
                public TypeNode PhiType => PhiBuilder.Type;

                /// <summary>
                /// Returns the location of the phi node.
                /// </summary>
                public Location Location => PhiBuilder.PhiValue.Location;
            }

            #endregion

            #region Instance

            /// <summary>
            /// Represents the internal marker value.
            /// </summary>
            private int markerValue;

            /// <summary>
            /// Represents the current block builder.
            /// </summary>
            private BasicBlock.Builder? blockBuilder;

            /// <summary>
            /// Value cache for SSA GetValue and SetValue functionality.
            /// </summary>
            private readonly Dictionary<TVariable, Value> values =
                new Dictionary<TVariable, Value>();

            /// <summary>
            /// Container for incomplete "phis" that have to be wired during block
            /// sealing.
            /// </summary>
            private readonly Dictionary<TVariable, IncompletePhi> incompletePhis =
                new Dictionary<TVariable, IncompletePhi>();

            /// <summary>
            /// Constructs a new SSA block.
            /// </summary>
            /// <param name="parent">The associated parent builder.</param>
            /// <param name="block">The current block.</param>
            internal ValueContainer(SSABuilder<TVariable> parent, BasicBlock block)
            {
                Parent = parent;
                Block = block;
            }

            #endregion

            #region Properties

            /// <summary>
            /// Returns the parent SSA builder.
            /// </summary>
            public SSABuilder<TVariable> Parent { get; }

            /// <summary>
            /// Returns the associated basic block.
            /// </summary>
            public BasicBlock Block { get; }

            /// <summary>
            /// Returns the associated block builder.
            /// </summary>
            public BasicBlock.Builder Builder
            {
                get
                {
                    blockBuilder ??= Parent.MethodBuilder[Block];
                    return blockBuilder;
                }
            }

            /// <summary>
            /// Returns True if this block is sealed.
            /// </summary>
            public bool IsSealed { get; private set; }

            /// <summary>
            /// Returns true if this block can be sealed.
            /// </summary>
            public bool CanSeal
            {
                get
                {
                    if (IsSealed)
                        return false;
                    foreach (var predecessor in Block.Predecessors)
                    {
                        var valueContainer = Parent[predecessor];
                        if (!valueContainer.IsProcessed &&
                            !valueContainer.IsSealed)
                        {
                            return false;
                        }
                    }
                    return true;
                }
            }

            /// <summary>
            /// Returns true if this block has been processed.
            /// </summary>
            public bool IsProcessed { get; set; }

            #endregion

            #region Methods

            /// <summary>
            /// Marks the current block with the new marker value.
            /// </summary>
            /// <param name="newMarker">The new value to apply.</param>
            /// <returns>
            /// True, if the old marker was not equal to the new marker
            /// (the block was not marked with the new marker value).
            /// </returns>
            public bool Mark(int newMarker) =>
                Interlocked.Exchange(ref markerValue, newMarker) != newMarker;

            /// <summary>
            /// Sets the given variable to the given value.
            /// </summary>
            /// <param name="var">The variable reference.</param>
            /// <param name="value">The value to set.</param>
            public void SetValue(TVariable var, Value value) =>
                values[var] = value;

            /// <summary>
            /// Returns the value of the given variable.
            /// </summary>
            /// <param name="var">The variable reference.</param>
            /// <param name="markerProvider">A provider of new marker values.</param>
            /// <returns>The value of the given variable.</returns>
            public Value GetValue(TVariable var, ref MarkerProvider markerProvider) =>
                values.TryGetValue(var, out Value? value)
                ? value
                : GetValueRecursive(var, ref markerProvider);

            /// <summary>
            /// Removes the value of the given variable.
            /// </summary>
            /// <param name="var">The variable reference.</param>
            public void RemoveValue(TVariable var) => values.Remove(var);

            /// <summary>
            /// Peeks a value: the first one found, depth first in the order of the
            /// predecessors. This method only retrieves a value from a predecessor but
            /// does not build any phi nodes. It does not recurse: a kernel with many
            /// inlined calls has chains of thousands of blocks.
            /// </summary>
            /// <param name="var">The variable reference.</param>
            /// <param name="marker">The current marker to break cycles.</param>
            /// <returns></returns>
            private Value? PeekValue(TVariable var, int marker)
            {
                // Blocks still to visit, only needed once paths join
                Stack<ValueContainer>? others = null;
                ValueContainer? current = this;
                while (current != null)
                {
                    ValueContainer? next = null;
                    if (current.IsProcessed && current.Mark(marker))
                    {
                        if (current.values.TryGetValue(var, out Value? value))
                            return value;
                        var predecessors = current.Block.Predecessors;
                        for (int i = predecessors.Length - 1; i > 0; --i)
                        {
                            others ??= new Stack<ValueContainer>();
                            others.Push(Parent[predecessors[i]]);
                        }
                        if (predecessors.Length > 0)
                            next = Parent[predecessors[0]];
                    }
                    if (next == null && others != null && others.Count > 0)
                        next = others.Pop();
                    current = next;
                }
                return null;
            }

            //
            // Implements an adapted version of the SSA-construction algorithm from the
            // paper: Simple and Efficient Construction of Static Single Assignment Form
            //

            /// <summary>
            /// Returns the value of the given variable by asking the predecessors.
            /// This method recursively constructs required phi nodes to break cycles.
            /// </summary>
            /// <param name="var">The variable reference.</param>
            /// <param name="markerProvider">A provider of new marker values.</param>
            /// <returns>The value of the given variable.</returns>
            private Value GetValueRecursive(
                TVariable var,
                ref MarkerProvider markerProvider)
            {
                Block.Assert(Block.Predecessors.Length > 0);
                Value value;
                if (Block.Predecessors.Length == 1 && IsSealed)
                {
                    // Walk up the straight chain of blocks in a loop: a kernel with many
                    // inlined calls has thousands of them in a row, and one nested call
                    // per block ended the process with a stack overflow.
                    var source = Parent[Block.Predecessors[0]];
                    while (!source.values.ContainsKey(var) &&
                        source.Block.Predecessors.Length == 1 &&
                        source.IsSealed)
                    {
                        source = Parent[source.Block.Predecessors[0]];
                    }
                    value = source.GetValue(var, ref markerProvider);

                    // Every block on the way knows the value from now on
                    for (var container = Parent[Block.Predecessors[0]];
                        container != source;
                        container = Parent[container.Block.Predecessors[0]])
                    {
                        container.SetValue(var, value);
                    }
                }
                else
                {
                    // Insert the actual phi value
                    var peekedValue =
                        PeekValue(var, markerProvider.CreateMarker()).AsNotNull();
                    // Let the phi point to the beginning of the current block
                    var phiBuilder = Builder.CreatePhi(
                        Builder.BasicBlock.Location,
                        GetPhiType(var, peekedValue, ref markerProvider));
                    value = phiBuilder.PhiValue;

                    var incompletePhi = new IncompletePhi(var, phiBuilder);
                    if (IsSealed)
                    {
                        SetValue(var, value);
                        value = SetupPhiArguments(incompletePhi, ref markerProvider);
                    }
                    else
                    {
                        incompletePhis[var] = incompletePhi;
                    }
                }
                SetValue(var, value);
                return value;
            }

            /// <summary>
            /// The type of a new phi for <paramref name="var"/>. Normally the type of the
            /// first value found in a predecessor (<paramref name="peekedValue"/>); every
            /// argument is converted to it. A comparison result is an Int1 here but an int32
            /// on the IL evaluation stack, so when the first value found is an Int1 and
            /// another path carries a wider integer, the phi takes the integer type:
            /// Roslyn compiles `v >= 40 ? 2 : (v >= 15 ? 1 : 0)` to a stack slot that merges
            /// the constant 2 with `!(v &lt; 15)`, and an Int1 phi turned the 2 into `true`
            /// (stored as 1) on every GPU backend (SpawnDev.Codecs VP8 loop filter,
            /// 2026-10-22). Which value is found first depends on predecessor order, so the
            /// same shape compiled correctly in other kernels.
            /// All values that reach this block count, not the first one of each predecessor:
            /// in `f(k == 3 ? type : type != 0 ? 1 : 0, k == 3 ? 3 : 2)` the first argument is
            /// read behind the branches of the second one, where every predecessor leads to
            /// the same two values, and the type 2 became a 1 (SpawnDev.Codecs AV1 loop
            /// restoration, 2026-12-23).
            /// </summary>
            private TypeNode GetPhiType(
                TVariable var,
                Value peekedValue,
                ref MarkerProvider markerProvider)
            {
                if (peekedValue.Type is PointerType)
                {
                    return GetAddressType(GetReachingValues(var, ref markerProvider)) ??
                        peekedValue.Type;
                }
                if (peekedValue.BasicValueType != BasicValueType.Int1)
                    return peekedValue.Type;

                var widest = BasicValueType.Int1;
                foreach (var other in GetReachingValues(var, ref markerProvider))
                {
                    var otherType = other.BasicValueType;
                    if (otherType >= BasicValueType.Int8 &&
                        otherType <= BasicValueType.Int64 &&
                        otherType > widest)
                    {
                        widest = otherType;
                    }
                }
                if (widest == BasicValueType.Int1)
                    return peekedValue.Type;

                // IL stack semantics: Int8/Int16 are int32 on the evaluation stack.
                if (widest < BasicValueType.Int32)
                    widest = BasicValueType.Int32;
                return Builder.GetPrimitiveType(widest);
            }

            /// <summary>
            /// Returns the values known so far that reach this block as the value of
            /// <paramref name="var"/>.
            /// </summary>
            private List<Value> GetReachingValues(
                TVariable var,
                ref MarkerProvider markerProvider)
            {
                var result = new List<Value>();
                int marker = markerProvider.CreateMarker();
                var toVisit = new Stack<BasicBlock>();
                foreach (var predecessor in Block.Predecessors)
                    toVisit.Push(predecessor);
                while (toVisit.Count > 0)
                {
                    var container = Parent[toVisit.Pop()];
                    if (!container.IsProcessed || !container.Mark(marker))
                        continue;
                    if (!container.values.TryGetValue(var, out Value? other))
                    {
                        foreach (var predecessor in container.Block.Predecessors)
                            toVisit.Push(predecessor);
                        continue;
                    }
                    result.Add(other);
                }
                return result;
            }

            /// <summary>
            /// The type for several addresses. In `flag ? p : null` the second one is a
            /// number without a type, and the addresses can lie in different kinds of
            /// memory.
            /// </summary>
            private PointerType? GetAddressType(List<Value> addresses)
            {
                PointerType? result = null;
                foreach (var address in addresses)
                {
                    if (address.Type is not PointerType type ||
                        AddressComparison.IsNull(address))
                    {
                        continue;
                    }
                    if (result is null)
                    {
                        result = type;
                        continue;
                    }
                    result = Builder.CreatePointerType(
                        result.ElementType.IsVoidType
                        ? type.ElementType
                        : result.ElementType,
                        result.AddressSpace == type.AddressSpace
                        ? result.AddressSpace
                        : MemoryAddressSpace.Generic);
                }
                return result;
            }

            /// <summary>
            /// Gives an address the type of the phi it goes into.
            /// </summary>
            private static Value ConvertAddress(
                IRBuilder builder,
                Location location,
                Value address,
                PointerType targetType)
            {
                if (AddressComparison.IsNull(address))
                    return builder.CreateNull(location, targetType);
                if (address.Type is not PointerType type ||
                    targetType.AddressSpace != MemoryAddressSpace.Generic &&
                    targetType.AddressSpace != type.AddressSpace)
                {
                    return address;
                }
                return builder.CreatePointerCast(
                    location,
                    builder.CreateAddressSpaceCast(
                        location,
                        address,
                        targetType.AddressSpace),
                    targetType.ElementType);
            }

            /// <summary>
            /// Setups phi arguments for the given variable reference and the given
            /// phi parameter. This method is invoked for sealed blocks during CPS
            /// construction or during the sealing process in the last step.
            /// </summary>
            /// <param name="incompletePhi">An incomplete phi node to complete.</param>
            /// <param name="markerProvider">A provider of new marker values.</param>
            private Value SetupPhiArguments(
                IncompletePhi incompletePhi,
                ref MarkerProvider markerProvider)
            {
                var phiBuilder = incompletePhi.PhiBuilder;
                foreach (var predecessor in Block.Predecessors)
                {
                    var valueContainer = Parent[predecessor];

                    // Get the related predecessor value
                    var value = valueContainer.GetValue(
                        incompletePhi.VariableRef,
                        ref markerProvider);

                    // Convert the value into the target type
                    if (incompletePhi.PhiType is PrimitiveType primitiveType)
                    {
                        // Use the predecessor block to convert the value
                        value = valueContainer.Builder.CreateConvert(
                            incompletePhi.Location,
                            value,
                            primitiveType);
                    }
                    else if (incompletePhi.PhiType is PointerType pointerType &&
                        value.Type != pointerType)
                    {
                        value = ConvertAddress(
                            valueContainer.Builder,
                            incompletePhi.Location,
                            value,
                            pointerType);
                    }

                    // Set argument value
                    phiBuilder.AddArgument(predecessor, value);
                }
                incompletePhi.Location.Assert(
                    phiBuilder.Count == Block.Predecessors.Length);
                var phiValue = phiBuilder.Seal();
                return phiValue.TryRemoveTrivialPhi(Parent.MethodBuilder);
            }

            /// <summary>
            /// Seals this block (called when all predecessors have been seen) and
            /// wires all (previously unwired) phi nodes.
            /// </summary>
            /// <param name="markerProvider">A provider of new marker values.</param>
            public void Seal(ref MarkerProvider markerProvider)
            {
                Block.Assert(!IsSealed);
                foreach (var var in incompletePhis.Values)
                    SetupPhiArguments(var, ref markerProvider);
                IsSealed = true;
                incompletePhis.Clear();
            }

            /// <summary>
            /// Tries to seal all successor blocks of this one.
            /// </summary>
            /// <param name="markerProvider">A provider of new marker values.</param>
            public void TrySealSuccessors(ref MarkerProvider markerProvider)
            {
                Block.Assert(IsProcessed);
                foreach (var successor in Block.Successors)
                {
                    var valueContainer = Parent[successor];
                    if (valueContainer.IsProcessed && valueContainer.CanSeal)
                        valueContainer.Seal(ref markerProvider);
                }
            }

            #endregion

            #region Objects

            /// <summary>
            /// Returns the string representation of this block.
            /// </summary>
            /// <returns>The string representation of this block.</returns>
            public override string ToString() => Block.ToString();

            #endregion
        }

        /// <summary>
        /// Provides <see cref="ValueContainer"/> instances.
        /// </summary>
        private readonly struct ValueContainerProvider :
            IBasicBlockMapValueProvider<ValueContainer>
        {
            /// <summary>
            /// Constructs a new container provider.
            /// </summary>
            /// <param name="parent">The parent SSA builder.</param>
            public ValueContainerProvider(SSABuilder<TVariable> parent)
            {
                Parent = parent;
            }

            /// <summary>
            /// Returns the parent SSA builder.
            /// </summary>
            public SSABuilder<TVariable> Parent { get; }

            /// <summary>
            /// Creates a new <see cref="ValueContainer"/> instance.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public readonly ValueContainer GetValue(
                BasicBlock block,
                int traversalIndex) =>
                new ValueContainer(Parent, block);
        }

        #endregion

        #region Static

        /// <summary>
        /// Creates a new SSA builder.
        /// </summary>
        /// <param name="methodBuilder">The current method builder.</param>
        /// <returns>The created SSA builder.</returns>
        public static SSABuilder<TVariable> Create(
            Method.Builder methodBuilder) =>
            Create(methodBuilder, methodBuilder.SourceBlocks);

        /// <summary>
        /// Creates a new SSA builder.
        /// </summary>
        /// <param name="methodBuilder">The current method builder.</param>
        /// <param name="blockCollection">The block collection.</param>
        /// <returns>The created SSA builder.</returns>
        public static SSABuilder<TVariable> Create(
            Method.Builder methodBuilder,
            in BlockCollection blockCollection) =>
            new SSABuilder<TVariable>(
                methodBuilder ?? throw new ArgumentNullException(nameof(methodBuilder)),
                blockCollection);

        #endregion

        #region Instance

        private int markerValue;
        private readonly BasicBlockMap<ValueContainer> mapping;

        /// <summary>
        /// Constructs a new SSA builder.
        /// </summary>
        /// <param name="methodBuilder">The current method builder.</param>
        /// <param name="blockCollection">The block collection.</param>
        private SSABuilder(
            Method.Builder methodBuilder,
            in BlockCollection blockCollection)
        {
            methodBuilder.AssertNoControlFlowUpdate();

            MethodBuilder = methodBuilder;
            Blocks = blockCollection;

            mapping = blockCollection.CreateMap(new ValueContainerProvider(this));
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated method builder.
        /// </summary>
        public Method.Builder MethodBuilder { get; }

        /// <summary>
        /// Returns the underlying list of blocks.
        /// </summary>
        public BlockCollection Blocks { get; }

        /// <summary>
        /// Returns the internal value container for the given block.
        /// </summary>
        /// <param name="block">The basic block.</param>
        /// <returns>The resolved value container.</returns>
        private ValueContainer this[BasicBlock block] => mapping[block];

        #endregion

        #region Methods

        /// <summary>
        /// Sets the given variable to the given value.
        /// </summary>
        /// <param name="block">The target block.</param>
        /// <param name="var">The variable reference.</param>
        /// <param name="value">The value to set.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void SetValue(BasicBlock block, TVariable var, Value value)
        {
            var valueContainer = this[block];
            valueContainer.SetValue(var, value);
        }

        /// <summary>
        /// Returns the value of the given variable.
        /// </summary>
        /// <param name="block">The target block.</param>
        /// <param name="var">The variable reference.</param>
        /// <returns>The value of the given variable.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Value GetValue(BasicBlock block, TVariable var)
        {
            var markerProvider = new MarkerProvider(markerValue);
            var valueContainer = this[block];
            var result = valueContainer.GetValue(var, ref markerProvider);
            markerProvider.Apply(ref markerValue);
            return result;
        }

        /// <summary>
        /// Removes the value of the given variable.
        /// </summary>
        /// <param name="block">The target block.</param>
        /// <param name="var">The variable reference.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void RemoveValue(BasicBlock block, TVariable var)
        {
            var valueContainer = this[block];
            valueContainer.RemoveValue(var);
        }

        /// <summary>
        /// Tries to process the associated block.
        /// </summary>
        /// <param name="block">The target block.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool Process(BasicBlock block)
        {
            var container = this[block];
            return !container.IsProcessed && (container.IsProcessed = true);
        }

        /// <summary>
        /// Tries to seals the associated block.
        /// </summary>
        /// <param name="container">The container to seal.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void Seal(ValueContainer container)
        {
            container.Block.Assert(container.CanSeal);
            var markerProvider = new MarkerProvider(markerValue);
            container.Seal(ref markerProvider);
            markerProvider.Apply(ref markerValue);
        }

        /// <summary>
        /// Tries to seals the associated node.
        /// </summary>
        /// <param name="block">The target block.</param>
        public bool Seal(BasicBlock block)
        {
            var valueContainer = this[block];
            if (valueContainer.CanSeal)
            {
                Seal(valueContainer);
                return true;
            }
            return false;
        }

        /// <summary>
        /// Tries to process the given node while always trying to seal the given node.
        /// </summary>
        /// <param name="block">The basic block.</param>
        /// <returns>True, if the node has not been processed.</returns>
        public bool ProcessAndSeal(BasicBlock block)
        {
            var valueContainer = this[block];
            if (valueContainer.CanSeal)
                Seal(valueContainer);
            return !valueContainer.IsProcessed &&
                (valueContainer.IsProcessed = true);
        }

        /// <summary>
        /// Tries to seal all successors of the given block.
        /// </summary>
        public void TrySealSuccessors(BasicBlock block)
        {
            var valueContainer = this[block];
            block.Assert(valueContainer.IsProcessed);
            var markerProvider = new MarkerProvider(markerValue);
            valueContainer.TrySealSuccessors(ref markerProvider);
            markerProvider.Apply(ref markerValue);
        }

        /// <summary>
        /// Seals all remaining blocks in the appropriate order.
        /// </summary>
        public void SealRemainingBlocks()
        {
            // Seal all unsealed blocks to close back edges
            var markerProvider = new MarkerProvider(markerValue);
            foreach (var (block, container) in mapping)
            {
                if (container.CanSeal)
                    container.Seal(ref markerProvider);
                else
                    block.Assert(container.IsSealed);
            }
            markerProvider.Apply(ref markerValue);
        }

        /// <summary>
        /// Asserts that all blocks have been sealed.
        /// </summary>
        /// <remarks>
        /// This operation is only available in debug mode.
        /// </remarks>
        [Conditional("DEBUG")]
        public void AssertAllSealed()
        {
            foreach (var (block, container) in mapping)
                block.Assert(container.IsSealed);
        }

        #endregion
    }
}
