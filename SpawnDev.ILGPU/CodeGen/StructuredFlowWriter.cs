using System;
using System.Collections.Generic;
using System.Text;
using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Values;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>What <see cref="StructuredFlowWriter"/> needs from the generator of a language.</summary>
public abstract class StructuredFlowTarget
{
    /// <summary>The text written so far.</summary>
    public abstract StringBuilder Text { get; }
    /// <summary>Writes a line at the current indentation.</summary>
    public abstract void Line(string text);
    /// <summary>Indents the lines that follow by one more level.</summary>
    public abstract void Indent();
    /// <summary>Takes back <see cref="Indent"/>.</summary>
    public abstract void Unindent();
    /// <summary>Writes the values of a block, without its branch.</summary>
    public abstract void Block(BasicBlock block);
    /// <summary>Writes a return.</summary>
    public abstract void Return(ReturnTerminator terminator);
    /// <summary>Assigns the phis of <paramref name="target"/> their values for the edge from <paramref name="source"/>.</summary>
    public abstract void Phis(BasicBlock target, BasicBlock source);
    /// <summary>The name of a value that is already written.</summary>
    public abstract string Name(Value value);
    /// <summary>Declares a bool that starts as false, here, and returns its name.</summary>
    public abstract string NewFlag();
    /// <summary>The line that starts an endless loop, with its open brace.</summary>
    public abstract string LoopStart();
}

/// <summary>
/// Writes a function's blocks as nested ifs and loops, each block once, for any control flow in which every loop has one entry.
/// </summary>
/// <remarks>
/// <para>WGSL and GLSL have no goto, and their <c>break</c> and <c>continue</c> only reach the innermost loop. The place of a
/// block follows from the dominator tree and the loops alone:</para>
/// <list type="bullet">
/// <item>one way in: in the arm of the branch that leads to it;</item>
/// <item>several ways in: after the branch in its immediate dominator (the last block all paths to it pass);</item>
/// <item>outside a loop its immediate dominator is in: after that loop.</item>
/// </list>
/// <para>A jump to a block that is written further on just ends its path. Where such a path passes the place of another block,
/// that one gets a flag, which every jump to it sets: <c>if (flag) { .. }</c>. A jump out of several loops breaks out of the
/// innermost one; a flag then takes it out of the next. The same for a jump to the start of an outer loop.</para>
/// <para>The first exit of a loop sets no flag: its flag follows from the others, right after the loop. WORKAROUND: DXC, the
/// compiler behind Chrome's WebGPU on Windows, turned a loop that sets a flag where its counter ends it, and code that reads the
/// same buffer behind it, into a program its own validator refuses ("Resource handle should returned by createHandle").</para>
/// <para>Values stay in scope: a value is only used in blocks its own block dominates, and those are written after it at the
/// same level or deeper. After "Beyond Relooper" (Ramsey, 2022), with flags instead of labels.</para>
/// </remarks>
public sealed class StructuredFlowWriter
{
    /// <summary>WGSL allows 127 levels of nesting.</summary>
    const int DeepestNesting = 100;

    /// <summary>True when an inner loop jumps to the start of an outer one: <c>while (a) { while (b) { if (c) goto next; } ..
    /// next: ; }</c>. WebGPU's writer for kernels with barriers does not know that jump.</summary>
    public static bool JumpsToOuterLoop(Method method)
    {
        var writer = new StructuredFlowWriter(method, null!);
        foreach (var (header, loop) in writer._loops)
            foreach (var from in header.Predecessors)
                if (loop.Body.Contains(from) && writer._inner[from] != loop) return true;
        return false;
    }

    sealed class Loop
    {
        public readonly HashSet<BasicBlock> Body = new();
        public readonly List<BasicBlock> After = new();        // written after it, in order
        public readonly List<(BasicBlock Target, bool Again)> GoesOn = new();   // jumps that go on from its end: to a later block or an outer loop's start
        public BasicBlock Header = null!;
        public Loop? Parent;
        public bool Open;
        public readonly List<(BasicBlock Target, bool Again)> Exits = new();    // all jumps out of it
        public (BasicBlock Target, bool Again)? FirstExit;      // the one that sets no flag
        public bool AgainFromInside;                            // an inner loop jumps to its start
        public string Again = "";
    }

    enum Kind { Inline, Later, Again }

    readonly StructuredFlowTarget _to;
    readonly Method _method;
    readonly Dictionary<BasicBlock, Loop> _loops = new();
    readonly Dictionary<BasicBlock, Loop> _inner = new();       // the innermost loop a block is in
    readonly Dictionary<BasicBlock, List<BasicBlock>> _joins = new();
    readonly HashSet<BasicBlock> _inline = new();
    readonly HashSet<BasicBlock> _flagged = new();              // passed on the way to another one: written as `if (flag) { .. }`
    readonly HashSet<BasicBlock> _hasFlag = new();              // these, and those whose flag tells which way a loop was left
    readonly Dictionary<BasicBlock, string> _flags = new();
    readonly HashSet<(BasicBlock, int)> _goesOn = new();        // arms whose end is reached: code after the if runs next
    readonly Dictionary<(BasicBlock, int), int> _size = new();
    // What is written after the current place, the next one last; a loop stands for its closing brace.
    readonly List<(BasicBlock? Block, Loop? Loop)> _pending = new();
    static readonly List<BasicBlock> None = new();
    readonly bool _twoEntries;                                  // a loop has two: no nesting of ifs and loops says that
    bool _writing;
    int _depth;

    StructuredFlowWriter(Method method, StructuredFlowTarget to)
    {
        _method = method;
        _to = to;
        var blocks = method.Blocks;
        var dominators = blocks.CreateDominators();
        var waysIn = new Dictionary<BasicBlock, int>();
        var work = new Stack<BasicBlock>();
        // Reverse post order: a block comes before those it leads to, an outer loop before the loops in it.
        var order = new Dictionary<BasicBlock, int>();
        foreach (var block in blocks) order[block] = order.Count;
        foreach (var block in blocks)
            foreach (var target in block.Successors)
            {
                if (!dominators.Dominates(target, block))
                {
                    waysIn[target] = waysIn.GetValueOrDefault(target) + 1;
                    _twoEntries |= order[target] <= order[block];
                    continue;
                }
                if (!_loops.TryGetValue(target, out var loop)) _loops[target] = loop = new Loop { Header = target };
                loop.Body.Add(target);
                if (loop.Body.Add(block)) work.Push(block);
                while (work.Count > 0)
                    foreach (var from in work.Pop().Predecessors)
                        if (loop.Body.Add(from)) work.Push(from);
            }
        foreach (var block in blocks)
            if (_loops.TryGetValue(block, out var loop))
            {
                loop.Parent = _inner.GetValueOrDefault(block);
                foreach (var member in loop.Body) _inner[member] = loop;
            }
        foreach (var block in blocks)
        {
            if (block == method.EntryBlock) continue;
            var owner = dominators.GetImmediateDominator(block);
            Loop? left = null;
            for (var loop = _inner.GetValueOrDefault(owner); loop != null && !loop.Body.Contains(block); loop = loop.Parent) left = loop;
            if (left != null) left.After.Add(block);
            else if (waysIn.GetValueOrDefault(block) < 2) _inline.Add(block);
            else
            {
                if (!_joins.TryGetValue(owner, out var list)) _joins[owner] = list = new List<BasicBlock>();
                list.Add(block);
            }
        }
    }

    /// <summary>
    /// Writes the blocks of <paramref name="method"/>.
    /// </summary>
    /// <returns>False when that is not possible: a loop has two entries, or the code would be nested too deeply. Nothing was
    /// written then.</returns>
    public static bool TryWrite(Method method, StructuredFlowTarget to)
    {
        var writer = new StructuredFlowWriter(method, to);
        if (writer._twoEntries) return false;
        writer.FindFlags();
        try { writer.Start(writing: false); }
        catch (TooDeep) { return false; }
        writer.Start(writing: true);
        return true;
    }

    /// <summary>Ends the first pass at once: going on to the end could take more stack than a browser has.</summary>
    sealed class TooDeep : Exception { }

    void Start(bool writing)
    {
        _depth = 0;
        foreach (var loop in _loops.Values) loop.Open = false;
        _pending.Clear();
        _writing = writing;
        Write(_method.EntryBlock, last: false);
    }

    // -- which blocks need a flag --

    enum Step { Visit, Next, BeginArm, EndArm, EndLoop }

    /// <summary>Walks the blocks in the order they are written, with a stack of its own: the walk goes as deep as the longest
    /// chain of ifs, and a browser's stack is small.</summary>
    void FindFlags()
    {
        var work = new Stack<(Step Step, BasicBlock Block, int Arm)>();
        var arms = new List<(BasicBlock Block, int Arm, int Pending, int Written)>();
        int written = 0;
        void Later(List<BasicBlock> blocks)
        {
            Expect(blocks);
            for (int k = blocks.Count - 1; k >= 0; k--) work.Push((Step.Next, blocks[k], 0));
        }
        void Edge(BasicBlock from, BasicBlock target)
        {
            var (kind, at, left) = Find(from, target);
            if (kind == Kind.Inline) { work.Push((Step.Visit, target, 0)); return; }
            foreach (var loop in left)
                if (!loop.Exits.Contains((target, kind == Kind.Again))) loop.Exits.Add((target, kind == Kind.Again));
            if (kind == Kind.Again)
            {
                if (left.Count == 0) return;
                _loops[target].AgainFromInside = true;
                foreach (var loop in left)
                    if (!loop.GoesOn.Contains((target, true))) loop.GoesOn.Add((target, true));
                return;
            }
            // Passed on the way: what stands between here (or the end of the outermost loop left) and the target.
            int start = left.Count == 0 ? _pending.Count : _pending.FindIndex(p => p.Loop == left[^1]);
            for (int k = at + 1; k < start; k++) _flagged.Add(_pending[k].Block!);
            for (int k = 0; k < left.Count - 1; k++)
            {
                _flagged.Add(target);
                if (!left[k].GoesOn.Contains((target, false))) left[k].GoesOn.Add((target, false));
            }
            for (int k = arms.Count - 1; k >= 0 && arms[k].Pending > at; k--)
                if (arms[k].Pending <= start) _goesOn.Add((arms[k].Block, arms[k].Arm));
        }

        work.Push((Step.Visit, _method.EntryBlock, 0));
        while (work.Count > 0)
        {
            var (step, block, arm) = work.Pop();
            switch (step)
            {
                case Step.Next:
                    Reached(block);
                    work.Push((Step.Visit, block, 0));
                    break;
                case Step.EndLoop:
                    _pending.RemoveAt(_pending.Count - 1);
                    break;
                case Step.BeginArm:
                    arms.Add((block, arm, _pending.Count, written));
                    Edge(block, Target(block.Terminator!, arm));
                    break;
                case Step.EndArm:
                    _size[(block, arm)] = written - arms[^1].Written;
                    arms.RemoveAt(arms.Count - 1);
                    break;
                case Step.Visit when _loops.TryGetValue(block, out var loop) && !loop.Open:
                    loop.Open = true;
                    Later(loop.After);
                    _pending.Add((null, loop));
                    work.Push((Step.EndLoop, block, 0));
                    work.Push((Step.Visit, block, 0));
                    break;
                case Step.Visit:
                    written++;
                    Later(_joins.GetValueOrDefault(block, None));
                    switch (block.Terminator)
                    {
                        case ReturnTerminator: break;
                        case UnconditionalBranch jump: Edge(block, jump.Target); break;
                        case ConditionalBranch branch:
                            for (int k = branch.NumTargets - 1; k >= 0; k--)
                            {
                                work.Push((Step.EndArm, block, k));
                                work.Push((Step.BeginArm, block, k));
                            }
                            break;
                        default: throw new NotSupportedException($"Unhandled terminator {block.Terminator} in {_method.Name}.");
                    }
                    break;
            }
        }
        FindFirstExits();
    }

    /// <summary>Finds the first exit of every loop. Where it needs a flag, all other exits of the loop need one too.</summary>
    void FindFirstExits()
    {
        // Reverse post order: the loop's own condition comes first.
        foreach (var block in _method.Blocks)
        {
            if (!_inner.TryGetValue(block, out var loop) || loop.FirstExit != null) continue;
            foreach (var target in block.Successors)
                if (!loop.Body.Contains(target))
                {
                    loop.FirstExit = (target, _loops.TryGetValue(target, out var outer) && outer.Body.Contains(block));
                    break;
                }
        }
        _hasFlag.UnionWith(_flagged);
        for (bool more = true; more;)
        {
            more = false;
            foreach (var loop in _loops.Values)
                if (loop.FirstExit is { } first && HasFlag(first))
                    foreach (var exit in loop.Exits)
                        if (exit != first && !exit.Again) more |= _hasFlag.Add(exit.Target);
        }
    }

    bool HasFlag((BasicBlock Target, bool Again) jump) => jump.Again || _hasFlag.Contains(jump.Target);

    string Flag((BasicBlock Target, bool Again) jump) => jump.Again ? _loops[jump.Target].Again : _flags[jump.Target];

    /// <summary>The flag of a loop's first exit, right after the loop: true when no other exit was taken.</summary>
    void FlagOfFirstExit(Loop loop)
    {
        if (!_writing || loop.FirstExit is not { } first || !HasFlag(first)) return;
        var others = new List<string>();
        foreach (var exit in loop.Exits)
            if (exit != first) others.Add(Flag(exit));
        Line($"{Flag(first)} = {(others.Count == 0 ? "true" : others.Count == 1 ? $"!{others[0]}" : $"!({string.Join(" || ", others)})")};");
    }

    /// <summary>Arm k of an if (0 = true) or a switch (its cases, then the default).</summary>
    static BasicBlock Target(TerminatorValue terminator, int arm) => terminator switch
    {
        IfBranch branch => arm == 0 ? branch.TrueTarget : branch.FalseTarget,
        SwitchBranch select => arm < select.NumCasesWithoutDefault ? select.GetCaseTarget(arm) : select.DefaultBlock,
        _ => throw new NotSupportedException($"Unhandled branch {terminator}."),
    };

    // -- shared by both walks --

    void Expect(List<BasicBlock> blocks)
    {
        for (int k = blocks.Count - 1; k >= 0; k--) _pending.Add((blocks[k], null));
    }

    void Reached(BasicBlock block)
    {
        if (_pending[^1].Block != block) throw new InvalidOperationException($"{_method.Name}: block {block.Id} is not the next one.");
        _pending.RemoveAt(_pending.Count - 1);
    }

    /// <summary>Where the jump to <paramref name="target"/> goes: the place in <see cref="_pending"/> and the loops it leaves,
    /// the innermost first.</summary>
    (Kind Kind, int At, List<Loop> Left) Find(BasicBlock from, BasicBlock target)
    {
        bool again = _loops.TryGetValue(target, out var to) && to.Open && to.Body.Contains(from);
        if (!again && _inline.Contains(target)) return (Kind.Inline, -1, NoLoops);
        List<Loop>? left = null;
        for (int k = _pending.Count - 1; k >= 0; k--)
        {
            var (block, loop) = _pending[k];
            if (again ? loop == to : block == target) return (again ? Kind.Again : Kind.Later, k, left ?? NoLoops);
            if (loop != null) (left ??= new()).Add(loop);
        }
        throw new InvalidOperationException($"{_method.Name}: no place for block {target.Id} after block {from.Id}.");
    }

    static readonly List<Loop> NoLoops = new();

    // -- writing --

    void Line(string text) { if (_writing) _to.Line(text); }

    void Open(string text)
    {
        Line(text);
        if (_writing) _to.Indent();
        if (++_depth > DeepestNesting) throw new TooDeep();
    }

    void Close(string text = "}")
    {
        _depth--;
        if (_writing) _to.Unindent();
        Line(text);
    }

    void DeclareFlags(List<BasicBlock> blocks)
    {
        if (!_writing) return;
        foreach (var block in blocks)
            if (_hasFlag.Contains(block)) _flags[block] = _to.NewFlag();
    }

    /// <summary>Writes a block and everything that has its place under it.</summary>
    /// <param name="block">The block.</param>
    /// <param name="last">True when the enclosing loop has no code after this: the next turn needs no <c>continue</c>.</param>
    void Write(BasicBlock block, bool last)
    {
        while (true)
        {
            BasicBlock? next = null;
            List<BasicBlock> after;
            if (_loops.TryGetValue(block, out var loop) && !loop.Open)
            {
                loop.Open = true;
                after = loop.After;
                Expect(after);
                DeclareFlags(after);
                _pending.Add((null, loop));
                Open(_writing ? _to.LoopStart() : "");
                if (loop.AgainFromInside && _writing) loop.Again = _to.NewFlag();
                Write(block, last: true);
                Close();
                _pending.RemoveAt(_pending.Count - 1);
                FlagOfFirstExit(loop);
                foreach (var jump in loop.GoesOn)
                {
                    Open(_writing ? $"if ({Flag(jump)}) {{" : "");
                    Line(jump.Again && loop.Parent == _loops[jump.Target] ? "continue;" : "break;");
                    Close();
                }
            }
            else
            {
                if (_writing) _to.Block(block);
                after = _joins.GetValueOrDefault(block, None);
                Expect(after);
                DeclareFlags(after);
                next = Branch(block, last && after.Count == 0);
            }

            if (next != null)
            {
                if (after.Count == 0) { block = next; continue; }
                Write(next, last: false);
            }
            next = null;
            for (int k = 0; k < after.Count; k++)
            {
                var join = after[k];
                bool isLast = k == after.Count - 1;
                Reached(join);
                if (_flagged.Contains(join))
                {
                    Open(_writing ? $"if ({_flags[join]}) {{" : "");
                    Write(join, last && isLast);
                    Close();
                }
                else if (isLast) next = join;
                else Write(join, last: false);
            }
            if (next == null) return;
            block = next;
        }
    }

    /// <summary>Writes the branch at the end of a block; returns the block that is written next at the same level.</summary>
    BasicBlock? Branch(BasicBlock block, bool last)
    {
        switch (block.Terminator)
        {
            case ReturnTerminator result:
                if (_writing) _to.Return(result);
                return null;
            case UnconditionalBranch jump:
                return Jump(block, jump.Target, last);
            case IfBranch branch:
                bool trueGoesOn = _goesOn.Contains((block, 0)), falseGoesOn = _goesOn.Contains((block, 1));
                string condition = _writing ? _to.Name(branch.Condition) : "";
                if (trueGoesOn && falseGoesOn)
                {
                    IfElse(block, condition, last);
                    return null;
                }
                // An arm that never gets to its end needs no else: `if (c) { ..; break; }` and the other arm after it. Of two such
                // arms the smaller one, but not the one that ends the loop's body.
                bool guardIsTrueArm = !trueGoesOn && (falseGoesOn
                    || (last && TurnsLoop(block, branch.TrueTarget) == TurnsLoop(block, branch.FalseTarget) || !last
                        ? _size[(block, 0)] <= _size[(block, 1)]
                        : TurnsLoop(block, branch.FalseTarget)));
                Open(_writing ? $"if ({(guardIsTrueArm ? "" : "!")}{condition}) {{" : "");
                Arm(block, guardIsTrueArm ? branch.TrueTarget : branch.FalseTarget, last: false);
                Close();
                return Jump(block, guardIsTrueArm ? branch.FalseTarget : branch.TrueTarget, last);
            case SwitchBranch select:
                // Not a `switch`: a break in it would leave the switch, not the loop, and ANGLE's D3D11 compiler cannot take one in a
                // loop of a vertex shader.
                string selector = _writing ? _to.Name(select.Condition) : "";
                int cases = select.NumCasesWithoutDefault;
                for (int k = 0; k <= cases; k++)
                {
                    string test = k < cases ? $"if ({selector} == {k}) {{" : "{";
                    if (k == 0) Open(test); else Close(k < cases ? $"}} else {test}" : "} else {");
                    if (k > 0) { if (_writing) _to.Indent(); _depth++; }
                    Arm(block, Target(select, k), last);
                }
                Close();
                return null;
            default:
                throw new NotSupportedException($"Unhandled terminator {block.Terminator} in {_method.Name}.");
        }
    }

    bool TurnsLoop(BasicBlock from, BasicBlock target)
    {
        var (kind, _, left) = Find(from, target);
        return kind == Kind.Again && left.Count == 0;
    }

    void Arm(BasicBlock block, BasicBlock target, bool last)
    {
        var next = Jump(block, target, last);
        if (next != null) Write(next, last);
    }

    /// <summary>Both arms go on after the if. An arm without code is left out.</summary>
    void IfElse(BasicBlock block, string condition, bool last)
    {
        var branch = (IfBranch)block.Terminator!;
        int start = _to.Text.Length;
        Open($"if ({condition}) {{");
        int body = _to.Text.Length;
        Arm(block, branch.TrueTarget, last);
        if (_writing && _to.Text.Length == body)
        {
            _to.Text.Length = start;
            _to.Unindent();
            _to.Line($"if (!{condition}) {{");
            _to.Indent();
            body = _to.Text.Length;
            Arm(block, branch.FalseTarget, last);
            bool empty = _to.Text.Length == body;
            Close();
            if (empty) _to.Text.Length = start;
            return;
        }
        int end = _to.Text.Length;
        Close("} else {");
        if (_writing) _to.Indent();
        _depth++;
        body = _to.Text.Length;
        Arm(block, branch.FalseTarget, last);
        if (_writing && _to.Text.Length == body) _to.Text.Length = end;
        Close();
    }

    /// <summary>Writes the way from one block to the next; returns the target when it is to be written right here.</summary>
    BasicBlock? Jump(BasicBlock from, BasicBlock target, bool last)
    {
        if (_writing) _to.Phis(target, from);
        var (kind, _, left) = Find(from, target);
        if (kind == Kind.Inline) return target;
        if (kind == Kind.Again && left.Count == 0)
        {
            if (!last) Line("continue;");
            return null;
        }
        var jump = (target, kind == Kind.Again);
        if (_writing && HasFlag(jump) && (left.Count == 0 || left[0].FirstExit != jump)) Line($"{Flag(jump)} = true;");
        if (left.Count > 0) Line("break;");
        return null;
    }
}
