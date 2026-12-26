// ---------------------------------------------------------------------------------------
//                                    SpawnDev.ILGPU
//
// File: BranchOnChosenMemory.cs
//
// This file is part of the SpawnDev ILGPU fork and is distributed under the University of
// Illinois Open Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Analyses;
using ILGPU.IR.Construction;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Writes accesses to memory that is chosen at run time as a branch for each memory it can be.
    /// </summary>
    /// <remarks>
    /// For backends whose language has no pointer variables (WebGPU, WebGL). After <c>var v = c ? a : b;</c>, or
    /// <c>(from, to) = (to, from);</c> in a loop, a view is a <see cref="Predicate"/> or a <see cref="PhiValue"/>. Two
    /// numbers are chosen instead: which memory it is, and where in it the view starts. Then <c>v[i]</c> becomes
    /// <c>if (memory == 0) x = a[start + i]; else x = b[start + i];</c>. The same goes for addresses
    /// (<c>ref (c ? ref a[i] : ref b[j])</c>), those of local variables included. Accesses to the same chosen memory
    /// that follow each other share a branch. What reaches a function, a structure or a comparison stays as it is: the
    /// backends refuse it.
    /// </remarks>
    public sealed class BranchOnChosenMemory : UnorderedTransformation
    {
        #region Nested Types

        /// <summary>One memory a value can be: a view, an array of the kernel or a local variable.</summary>
        private readonly struct Root
        {
            public Root(Value memory, bool indexed, FieldSpan? field)
            {
                Memory = memory;
                Indexed = indexed;
                Field = field;
            }

            public Value Memory { get; }

            /// <summary>False for a local variable: it has no elements.</summary>
            public bool Indexed { get; }

            /// <summary>The field of the element or variable that is addressed, if it is not all of it.</summary>
            public FieldSpan? Field { get; }

            /// <summary>The view of a parameter that is a structure is read from it anew at every use.</summary>
            public GetField? ParameterField =>
                Memory is GetField part && part.ObjectValue.Resolve() is Parameter ? part : null;

            public bool Matches(in Root other) =>
                Indexed == other.Indexed && Field.Equals(other.Field) && (Memory == other.Memory
                || ParameterField is { } field && other.ParameterField is { } otherField
                    && field.ObjectValue.Resolve() == otherField.ObjectValue.Resolve()
                    && field.FieldSpan.Equals(otherField.FieldSpan));
        }

        /// <summary>The way from an address or view to what it is a part of.</summary>
        private readonly struct Chain
        {
            private Chain(Value start, List<Value> links, List<FieldSpan> fields, bool isValid)
            {
                Base = start;
                Links = links;
                Fields = fields;
                IsValid = isValid;
            }

            /// <summary>A chosen value, or memory.</summary>
            public Value Base { get; }

            /// <summary>All sub-views and elements on the way: their offsets add up.</summary>
            public List<Value> Links { get; }

            /// <summary>The fields on the way, from the outer to the inner one.</summary>
            public List<FieldSpan> Fields { get; }

            /// <summary>False if an element is counted from a field: the offsets have different units.</summary>
            public bool IsValid { get; }

            public bool HasElement
            {
                get
                {
                    foreach (var link in Links)
                    {
                        if (!(link is SubViewValue))
                            return true;
                    }
                    return false;
                }
            }

            public static Chain Create(Value value)
            {
                var links = new List<Value>();
                var fields = new List<FieldSpan>();
                bool isValid = true;
                while (true)
                {
                    value = value.Resolve();
                    switch (value)
                    {
                        case AddressSpaceCast cast:
                            value = cast.Value;
                            break;
                        case AsAligned aligned:
                            value = aligned.Source;
                            break;
                        case SubViewValue subView:
                            links.Add(subView);
                            value = subView.Source;
                            break;
                        case LoadElementAddress element:
                            links.Add(element);
                            value = element.Source;
                            break;
                        case LoadArrayElementAddress element when element.Dimensions.Length == 1:
                            links.Add(element);
                            value = element.ArrayValue;
                            break;
                        case LoadFieldAddress field:
                            isValid &= links.Count < 1;
                            fields.Insert(0, field.FieldSpan);
                            value = field.Source;
                            break;
                        default:
                            return new Chain(value, links, fields, isValid);
                    }
                }
            }
        }

        /// <summary>Chosen values that depend on each other, and all that is done with them.</summary>
        private sealed class Component
        {
            public List<Value> Chosen { get; } = new List<Value>();
            public List<Root> Roots { get; } = new List<Root>();

            /// <summary>The roots each chosen value can be.</summary>
            public Dictionary<Value, SortedSet<int>> Reachable { get; } =
                new Dictionary<Value, SortedSet<int>>();
            public HashSet<Value> Accesses { get; } = new HashSet<Value>();
            public List<GetViewLength> Lengths { get; } = new List<GetViewLength>();

            /// <summary>The index of the root a value outside of this component is, or -1.</summary>
            public int IndexOf(in Chain chain)
            {
                var root = ToRoot(chain);
                for (int i = 0; i < Roots.Count; ++i)
                {
                    if (Roots[i].Matches(root))
                        return i;
                }
                return -1;
            }

            private static Root ToRoot(in Chain chain) => new Root(
                chain.Base,
                chain.Base.Type is ViewType || chain.HasElement,
                chain.Fields.Count > 0 ? chain.Fields[0] : (FieldSpan?)null);

            /// <summary>Finds the memories, and what is done with them. False if this has to stay as it is.</summary>
            public bool TryAnalyze()
            {
                bool hasFields = false, hasVariables = false;
                foreach (var chosen in Chosen)
                {
                    var reachable = new SortedSet<int>();
                    Reachable.Add(chosen, reachable);
                    foreach (var operand in OperandsOf(chosen))
                    {
                        var chain = Chain.Create(operand);
                        if (!chain.IsValid || chain.Fields.Count > 1)
                            return false;
                        if (IsChosen(chain.Base))
                        {
                            // a field of a chosen element would be another memory for each it can be
                            if (chain.Fields.Count > 0)
                                return false;
                            continue;
                        }
                        if (!IsMemory(chain))
                            return false;
                        int index = IndexOf(chain);
                        if (index < 0)
                        {
                            index = Roots.Count;
                            var root = ToRoot(chain);
                            Roots.Add(root);
                            hasFields |= root.Field.HasValue;
                            hasVariables |= !root.Indexed;
                        }
                        reachable.Add(index);
                    }
                }
                // what one chosen value can be, those chosen from it can be, too
                for (bool changed = true; changed;)
                {
                    changed = false;
                    foreach (var chosen in Chosen)
                    {
                        var reachable = Reachable[chosen];
                        int count = reachable.Count;
                        foreach (var operand in OperandsOf(chosen))
                        {
                            if (Reachable.TryGetValue(Chain.Create(operand).Base, out var others)
                                && others != reachable)
                            {
                                reachable.UnionWith(others);
                            }
                        }
                        changed |= reachable.Count != count;
                    }
                }
                return TryFindUses(hasFields || hasVariables);
            }

            private static bool IsMemory(in Chain chain) => chain.Base.Type switch
            {
                ViewType _ => chain.Base is Parameter || chain.Base is GetField || chain.Base is NewView || chain.Base is ViewCast,
                PointerType _ => chain.Base is Alloca alloca && alloca.IsSimpleAllocation != chain.HasElement
                    || chain.Base is Parameter && !chain.HasElement,
                ArrayType _ => chain.Base is NewArray && chain.HasElement,
                _ => false,
            };

            private bool TryFindUses(bool hasOtherThanElements)
            {
                var visited = new HashSet<Value>(Chosen);
                var work = new Stack<(Value Value, bool HasField)>();
                foreach (var chosen in Chosen)
                    work.Push((chosen, false));
                while (work.Count > 0)
                {
                    var (value, hasField) = work.Pop();
                    foreach (Value use in value.Uses)
                    {
                        switch (use)
                        {
                            case Predicate _:
                            case PhiValue _:
                                break;
                            case AddressSpaceCast _:
                            case AsAligned _:
                            case SubViewValue _:
                                if (visited.Add(use))
                                    work.Push((use, hasField));
                                break;
                            case LoadElementAddress element:
                                // counted from a field or a variable: there is no element behind it
                                if (element.Source.Resolve() != value
                                    || value.Type is PointerType && (hasOtherThanElements || hasField))
                                {
                                    return false;
                                }
                                if (visited.Add(use))
                                    work.Push((use, hasField));
                                break;
                            case LoadFieldAddress _:
                                if (visited.Add(use))
                                    work.Push((use, true));
                                break;
                            case GetViewLength length:
                                Lengths.Add(length);
                                break;
                            case Load _:
                                Accesses.Add(use);
                                break;
                            case Store store when store.Value.Resolve() != value:
                                Accesses.Add(use);
                                break;
                            case AtomicValue atomic when atomic.Value.Resolve() != value:
                                Accesses.Add(use);
                                break;
                            default:
                                return false;
                        }
                    }
                }
                return true;
            }

            /// <summary>True if every memory exists wherever it is accessed.</summary>
            public bool IsVisible(Dominators<Analyses.ControlFlowDirection.Forwards> dominators)
            {
                foreach (var root in Roots)
                {
                    var memory = root.Memory;
                    if (memory is Parameter || root.ParameterField != null)
                        continue;
                    foreach (var access in Accesses)
                    {
                        if (memory.BasicBlock == access.BasicBlock
                            ? !IsBefore(memory, access)
                            : !dominators.Dominates(memory.BasicBlock, access.BasicBlock))
                        {
                            return false;
                        }
                    }
                }
                return true;
            }

            private static bool IsBefore(Value first, Value second)
            {
                foreach (var entry in first.BasicBlock)
                {
                    if (entry.DirectTarget == first)
                        return true;
                    if (entry.DirectTarget == second)
                        return false;
                }
                return false;
            }
        }

        /// <summary>An access, and what is known about it before the first block is changed: phis are rebuilt with their block.</summary>
        private readonly struct Access
        {
            public Access(Component component, Value access, Value memory, Value start)
            {
                var chain = Chain.Create(access[0]);
                Component = component;
                Reachable = component.Reachable[chain.Base];
                Fields = chain.Fields;
                MemoryPart = memory;
                StartPart = start;
            }

            public Component Component { get; }
            public SortedSet<int> Reachable { get; }
            public List<FieldSpan> Fields { get; }
            public Value Memory => MemoryPart.Resolve();
            public Value Start => StartPart.Resolve();
            private Value MemoryPart { get; }
            private Value StartPart { get; }
        }

        /// <summary>Accesses to the same chosen memory in one block that share a branch, which stands where the last of them is.</summary>
        private sealed class Run
        {
            private readonly Value memory;
            private bool onlyLoads;
            private bool movesLoads;

            public Run(Value access, in Access place)
            {
                memory = place.Memory;
                Accesses.Add(access);
                onlyLoads = access is Load;
            }

            public List<Value> Accesses { get; } = new List<Value>();

            /// <summary>What is computed from the loads in front of the last access: it goes behind the branch.</summary>
            public HashSet<Value> Moved { get; } = new HashSet<Value>();

            private bool NeedsLoads(Value value)
            {
                foreach (var node in value.Nodes)
                {
                    var operand = node.Resolve();
                    if (Moved.Contains(operand) || Accesses.Contains(operand))
                        return true;
                }
                return false;
            }

            /// <summary>False if the access needs a branch of its own.</summary>
            public bool TryAdd(Value access, in Access place)
            {
                bool isLoad = access is Load;
                // loads that move would come behind this one if it writes
                if (memory != place.Memory || !isLoad && movesLoads || NeedsLoads(access))
                    return false;
                onlyLoads &= isLoad;
                Accesses.Add(access);
                return true;
            }

            /// <summary>False if no access behind <paramref name="value"/> can share the branch.</summary>
            public bool TryPass(Value value)
            {
                bool isLoad = value is Load;
                if (value is SideEffectValue && !(isLoad && onlyLoads))
                    return false;
                if (NeedsLoads(value))
                {
                    Moved.Add(value);
                    movesLoads |= isLoad;
                }
                return true;
            }
        }

        /// <summary>What is chosen instead of a view or an address.</summary>
        private enum Part { Memory, Start, Length }

        /// <summary>
        /// Builds one of the parts of the values of a component. Iterative: kernels are compiled in the browser, on a small stack.
        /// </summary>
        private sealed class Parts
        {
            private readonly Method.Builder builder;
            private readonly Component component;
            private readonly Constants constants;
            private readonly Part part;
            private readonly Dictionary<Value, Value> values = new Dictionary<Value, Value>();
            private readonly Stack<(PhiValue.Builder Part, PhiValue Source)> pendingPhis =
                new Stack<(PhiValue.Builder, PhiValue)>();

            public Parts(Method.Builder builder, Component component, Constants constants, Part part)
            {
                this.builder = builder;
                this.component = component;
                this.constants = constants;
                this.part = part;
            }

            /// <summary>The part of <paramref name="root"/>: with all it is chosen from.</summary>
            public Value Create(Value root)
            {
                root = root.Resolve();
                CreateAll(root);
                while (pendingPhis.Count > 0)
                {
                    var (phi, source) = pendingPhis.Pop();
                    for (int i = 0, e = source.Nodes.Length; i < e; ++i)
                    {
                        var operand = source.Nodes[i].Resolve();
                        CreateAll(operand);
                        phi.AddArgument(source.Sources[i], values[operand]);
                    }
                    phi.Seal();
                }
                return values[root];
            }

            private void CreateAll(Value root)
            {
                var work = new Stack<Value>();
                work.Push(root);
                while (work.Count > 0)
                {
                    var value = work.Peek();
                    if (values.ContainsKey(value))
                    {
                        work.Pop();
                        continue;
                    }
                    if (value is PhiValue phi)
                    {
                        // registered before its operands exist: a value a loop carries reaches itself
                        var blockBuilder = builder[phi.BasicBlock];
                        var phiPart = blockBuilder.CreatePhi(
                            phi.Location,
                            blockBuilder.GetPrimitiveType(BasicValueType.Int32));
                        values[value] = phiPart.PhiValue;
                        pendingPhis.Push((phiPart, phi));
                    }
                    else if (value is Predicate predicate)
                    {
                        var (whenTrue, whenFalse) = (predicate.TrueValue.Resolve(), predicate.FalseValue.Resolve());
                        if (Missing(whenTrue) || Missing(whenFalse))
                            continue;
                        values[value] = values[whenTrue] == values[whenFalse]
                            ? values[whenTrue]
                            : ChooseElementIndices.PositionAfter(builder, value).CreatePredicate(
                                value.Location,
                                predicate.Condition,
                                values[whenTrue],
                                values[whenFalse]);
                    }
                    else
                    {
                        var chain = Chain.Create(value);
                        if (IsChosen(chain.Base) && !HasLengthOfItsOwn(value) && Missing(chain.Base))
                            continue;
                        values[value] = part switch
                        {
                            Part.Memory => IsChosen(chain.Base)
                                ? values[chain.Base]
                                : constants[component.IndexOf(chain)],
                            Part.Start => CreateStart(value, chain),
                            _ => CreateLength(value, chain),
                        };
                    }
                    work.Pop();
                }

                bool Missing(Value value)
                {
                    if (values.ContainsKey(value))
                        return false;
                    work.Push(value);
                    return true;
                }
            }

            private bool HasLengthOfItsOwn(Value value) =>
                part == Part.Length && FindSubView(value) != null;

            private static SubViewValue? FindSubView(Value value)
            {
                while (true)
                {
                    switch (value.Resolve())
                    {
                        case AddressSpaceCast cast:
                            value = cast.Value;
                            break;
                        case AsAligned aligned:
                            value = aligned.Source;
                            break;
                        case SubViewValue subView:
                            return subView;
                        default:
                            return null;
                    }
                }
            }

            private Value CreateStart(Value value, in Chain chain)
            {
                Value start = IsChosen(chain.Base) ? values[chain.Base] : constants[0];
                if (chain.Links.Count < 1)
                    return start;
                var blockBuilder = PositionAfter(value);
                for (int i = chain.Links.Count - 1; i >= 0; --i)
                {
                    var offset = chain.Links[i] switch
                    {
                        SubViewValue subView => subView.Offset,
                        LoadElementAddress element => element.Offset,
                        var element => ((LoadArrayElementAddress)element).Dimensions[0],
                    };
                    var location = chain.Links[i].Location;
                    start = blockBuilder.CreateArithmetic(
                        location,
                        start,
                        ToInt32(blockBuilder, location, offset),
                        BinaryArithmeticKind.Add);
                }
                return start is PrimitiveValue constant ? constants.Create(constant.Int32Value) : start;
            }

            private Value CreateLength(Value value, in Chain chain)
            {
                if (FindSubView(value) is { } subView)
                    return ToInt32(PositionAfter(value), subView.Location, subView.Length);
                return IsChosen(chain.Base)
                    ? values[chain.Base]
                    : ToInt32(
                        PositionAfter(value),
                        value.Location,
                        PositionAfter(value).CreateGetViewLength(value.Location, chain.Base));
            }

            private Value ToInt32(BasicBlock.Builder blockBuilder, Location location, Value value)
            {
                Value result = blockBuilder.CreateConvert(location, value, BasicValueType.Int32);
                // a constant has no place of its own: one that is visible everywhere
                return result is PrimitiveValue constant ? constants.Create(constant.Int32Value) : result;
            }

            /// <summary>Parameters stand in front of the first block, whose constants come first.</summary>
            private BasicBlock.Builder PositionAfter(Value value) => value is Parameter
                ? constants.PositionBehind()
                : ChooseElementIndices.PositionAfter(builder, value);
        }

        /// <summary>Constants at the start of the method, visible everywhere.</summary>
        private sealed class Constants
        {
            private readonly BasicBlock.Builder entry;
            private readonly Dictionary<int, Value> values = new Dictionary<int, Value>();

            public Constants(Method.Builder builder)
            {
                entry = builder[builder.EntryBlock];
            }

            public Value this[int value] => Create(value);

            public Value Create(int value)
            {
                if (!values.TryGetValue(value, out var constant))
                {
                    // the caller may be about to add something to this block
                    int position = entry.InsertPosition;
                    entry.SetupInsertPositionToStart();
                    constant = entry.CreatePrimitiveValue(entry.BasicBlock.Location, value);
                    values.Add(value, constant);
                    entry.InsertPosition = position + 1;
                }
                return constant;
            }

            /// <summary>The first block, positioned behind all constants there are.</summary>
            public BasicBlock.Builder PositionBehind()
            {
                entry.InsertPosition = values.Count;
                return entry;
            }
        }

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new transformation.
        /// </summary>
        /// <param name="minimum">
        /// Values that can be fewer different memories than this stay as they are, for a backend that has a way of its own for them.
        /// </param>
        public BranchOnChosenMemory(int minimum)
        {
            Minimum = minimum;
        }

        /// <summary>The number of memories from which on a chosen value is lowered.</summary>
        public int Minimum { get; }

        #endregion

        #region Methods

        /// <summary>True for a view or an address that is chosen at run time.</summary>
        private static bool IsChosen(Value value) =>
            (value is Predicate || value is PhiValue) && (value.Type is ViewType || value.Type is PointerType);

        private static IEnumerable<Value> OperandsOf(Value chosen)
        {
            // the first operand of a predicate is its condition
            for (int i = chosen is Predicate ? 1 : 0; i < chosen.Nodes.Length; ++i)
                yield return chosen[i].Resolve();
        }

        private static List<Component> FindComponents(Method.Builder builder)
        {
            var all = new List<Value>();
            var parents = new Dictionary<Value, Value>();
            foreach (var block in builder.SourceBlocks)
            {
                foreach (var entry in block)
                {
                    Value value = entry.Value;
                    if (IsChosen(value) && parents.TryAdd(value, value))
                        all.Add(value);
                }
            }
            foreach (var chosen in all)
            {
                foreach (var operand in OperandsOf(chosen))
                {
                    var start = Chain.Create(operand).Base;
                    if (IsChosen(start) && parents.ContainsKey(start))
                        parents[Find(start)] = Find(chosen);
                }
            }
            var components = new Dictionary<Value, Component>();
            var result = new List<Component>();
            foreach (var chosen in all)
            {
                if (!components.TryGetValue(Find(chosen), out var component))
                {
                    components.Add(Find(chosen), component = new Component());
                    result.Add(component);
                }
                component.Chosen.Add(chosen);
            }
            return result;

            Value Find(Value value)
            {
                while (parents[value] != value)
                    value = parents[value] = parents[parents[value]];
                return value;
            }
        }

        /// <summary>Applies the transformation.</summary>
        protected override bool PerformTransformation(Method.Builder builder)
        {
            var components = FindComponents(builder);
            if (components.Count < 1)
                return false;
            var dominators = builder.SourceBlocks.CreateDominators();
            components.RemoveAll(component =>
                !component.TryAnalyze()
                || component.Roots.Count < Minimum
                || !component.IsVisible(dominators));
            if (components.Count < 1)
                return false;

            // Every part first (nothing is replaced while positions are looked up), then the accesses
            var constants = new Constants(builder);
            var places = new Dictionary<Value, Access>();
            var lengths = new List<(GetViewLength Length, Value Replacement)>();
            foreach (var component in components)
            {
                var memories = new Parts(builder, component, constants, Part.Memory);
                var starts = new Parts(builder, component, constants, Part.Start);
                var lengthParts = new Parts(builder, component, constants, Part.Length);
                foreach (var access in component.Accesses)
                {
                    var address = access[0].Resolve();
                    places.Add(
                        access,
                        new Access(component, access, memories.Create(address), starts.Create(address)));
                }
                foreach (var length in component.Lengths)
                {
                    var part = lengthParts.Create(length.View);
                    lengths.Add((length, ChooseElementIndices.PositionAfter(builder, length).CreateConvert(
                        length.Location,
                        part,
                        length.LengthType)));
                }
            }
            foreach (var (length, replacement) in lengths)
            {
                length.Replace(replacement);
                builder[length.BasicBlock].Remove(length);
            }

            var runs = new List<Run>();
            foreach (var block in builder.SourceBlocks)
                FindRuns(block, places, runs);
            // the last run of a block first: the blocks of the others stay the same
            for (int i = runs.Count - 1; i >= 0; --i)
                Lower(builder, runs[i], places);
            return true;
        }

        /// <summary>
        /// Finds accesses to the same chosen memory that need nothing of each other: <c>v[i].X * 2 + v[i].Y</c> is one branch.
        /// </summary>
        private static void FindRuns(BasicBlock block, Dictionary<Value, Access> places, List<Run> runs)
        {
            Run? run = null;
            foreach (var entry in block)
            {
                Value value = entry.Value;
                bool isAccess = places.TryGetValue(value, out var place);
                if (isAccess && (run == null || !run.TryAdd(value, place)))
                    runs.Add(run = new Run(value, place));
                else if (!isAccess && run != null && !run.TryPass(value))
                    run = null;
            }
        }

        /// <summary>Replaces the accesses by a branch for each memory.</summary>
        private static void Lower(
            Method.Builder builder,
            Run accesses,
            Dictionary<Value, Access> places)
        {
            var run = accesses.Accesses;
            var last = run[run.Count - 1];
            var location = last.Location;
            var component = places[last].Component;
            var reachable = new List<int>(places[last].Reachable);

            if (reachable.Count < 2)
            {
                // parts of one view: only the start is chosen
                foreach (var access in run)
                {
                    var block = builder[access.BasicBlock];
                    block.SetupInsertPosition(access);
                    var replacement = CreateAccess(block, access, component.Roots[reachable[0]], places[access]);
                    if (!(access is Store))
                        access.Replace(replacement);
                    block.Remove(access);
                }
                return;
            }

            // The last access leaves its block with the split, the others when they are removed. A removed value counts as
            // undefined: a load is replaced first
            var first = builder[last.BasicBlock];
            if (accesses.Moved.Count > 0)
                first.MoveBehind(last, accesses.Moved);
            var current = first;
            var join = current.SplitBlock(last);
            current.Terminator = null;

            var results = new List<(BasicBlock Block, Value[] Values)>();
            for (int i = 0; i < reachable.Count; ++i)
            {
                current.SetupInsertPositionToEnd();
                var body = current;
                if (i + 1 < reachable.Count)
                {
                    body = builder.CreateBasicBlock(location);
                    var next = builder.CreateBasicBlock(location);
                    var isMemory = current.CreateCompare(
                        location,
                        places[last].Memory,
                        current.CreatePrimitiveValue(location, reachable[i]),
                        CompareKind.Equal);
                    current.CreateIfBranch(location, isMemory, body.BasicBlock, next.BasicBlock);
                    current = next;
                }
                var root = component.Roots[reachable[i]];
                var values = new Value[run.Count];
                for (int j = 0; j < run.Count; ++j)
                    values[j] = CreateAccess(body, run[j], root, places[run[j]]);
                body.CreateBranch(location, join.BasicBlock);
                results.Add((body.BasicBlock, values));
            }

            join.SetupInsertPositionToStart();
            for (int j = 0; j < run.Count; ++j)
            {
                var access = run[j];
                if (access is Store)
                    continue;
                var phi = join.CreatePhi(access.Location, access.Type, results.Count);
                foreach (var (block, values) in results)
                    phi.AddArgument(block, values[j]);
                access.Replace(phi.Seal());
            }
            // Out of its block, but it would still count as a user of its operands: code placement waits for all users
            if (last is Store)
                last.Replace(join.CreateUndefined());
            for (int j = 0; j < run.Count - 1; ++j)
                first.Remove(run[j]);
        }

        /// <summary>The access, to one of the memories.</summary>
        private static Value CreateAccess(BasicBlock.Builder builder, Value access, in Root root, in Access place)
        {
            var location = access.Location;
            Value address = root.ParameterField is { } field
                ? builder.CreateGetField(location, field.ObjectValue, field.FieldSpan)
                : root.Memory;
            if (address.Type is ArrayType)
            {
                var element = builder.CreateLoadArrayElementAddress(location, address);
                element.Add(place.Start);
                address = element.Seal();
            }
            else if (root.Indexed)
            {
                address = builder.CreateLoadElementAddress(location, address, place.Start);
            }
            if (root.Field is { } span)
                address = builder.CreateLoadFieldAddress(location, address, span);
            foreach (var inner in place.Fields)
                address = builder.CreateLoadFieldAddress(location, address, inner);
            return access switch
            {
                Store store => builder.CreateStore(location, address, store.Value),
                GenericAtomic atomic =>
                    builder.CreateAtomic(location, address, atomic.Value, atomic.Kind, atomic.Flags),
                AtomicCAS atomic =>
                    builder.CreateAtomicCAS(location, address, atomic.Value, atomic.CompareValue, atomic.Flags),
                _ => builder.CreateLoad(location, address),
            };
        }

        #endregion
    }
}
