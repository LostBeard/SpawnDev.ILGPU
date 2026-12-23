using System.Collections.Generic;
using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Analyses.ControlFlowDirection;
using ILGPU.IR.Analyses.TraversalOrders;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// The blocks of a function that several paths run into before the if (or switch) they belong to is over, for the structured
/// WGSL and GLSL emitters. WGSL and GLSL have no goto, so such a block is written once, behind a flag that every path into it
/// sets, right after the branch that decides about it:
/// <code>
/// var sc = false;
/// if (a) { if (b) { sc = true; } else { x } } else { sc = true; }
/// if (sc) { the shared block }
/// </code>
/// </summary>
/// <remarks>
/// The branch a block belongs to is its immediate dominator: the last block that every path to it passes. Writing the block
/// there keeps every value in scope, because a value may only be used in blocks its own block dominates.
/// Before (up to 5.4.95) only a plain chain of tests with one shared target got a flag. Every other shape copied the shared
/// block, and all code after it up to the end of the if, into each path. For
/// <c>if (k &lt; n &amp;&amp; (m == 7 || (!dir &amp;&amp; dl != 0) || (dir &amp;&amp; tab[m] &gt; 180))) continue;</c> that is the rest of the loop
/// body, three times (Geordi, Codecs' Av1InterEncodeKernels, 2026-12-23).
/// </remarks>
public sealed class StructuredJoins
{
    /// <summary>Up to this many values the end of a function (a store and a return, say) is repeated on every path instead of
    /// getting a flag.</summary>
    const int SmallReturn = 12;

    static readonly IReadOnlyList<BasicBlock> None = new List<BasicBlock>();

    readonly Dictionary<BasicBlock, List<BasicBlock>> _joins = new();
    readonly Dictionary<BasicBlock, int> _waysIn = new();
    readonly Dictionary<BasicBlock, int> _order = new();
    readonly HashSet<BasicBlock> _loopHeaders = new();
    readonly HashSet<BasicBlock> _repeated = new();

    /// <summary>Analyzes the blocks of <paramref name="method"/>.</summary>
    public StructuredJoins(Method method)
    {
        var blocks = method.Blocks;
        var dominators = blocks.CreateDominators();
        // Counted per edge, not per predecessor: two cases of a switch may name the same target.
        foreach (var block in blocks)
        {
            _order[block] = _order.Count;
            foreach (var target in block.Successors)
                if (dominators.Dominates(target, block)) _loopHeaders.Add(target);   // a loop's back edge
                else _waysIn[target] = WaysIn(target) + 1;
        }
        // Reverse post order: a block comes before every block it leads to.
        foreach (var block in blocks)
        {
            if (WaysIn(block) < 2) continue;
            var owner = dominators.GetImmediateDominator(block);
            if (!_joins.TryGetValue(owner, out var list)) _joins[owner] = list = new List<BasicBlock>();
            list.Add(block);
        }
    }

    /// <summary>The blocks with several ways in whose immediate dominator is <paramref name="branch"/>, each one before those
    /// it leads to. The place where the arms of the branch meet is one of them.</summary>
    public IReadOnlyList<BasicBlock> Of(BasicBlock branch) => _joins.TryGetValue(branch, out var list) ? list : None;

    /// <summary>True when <paramref name="branch"/> has such a block inside <paramref name="loop"/>, other than
    /// <paramref name="merge"/>.</summary>
    public bool AnyInLoop(BasicBlock branch, BasicBlock? merge, Loops<ReversePostOrder, Forwards>.Node loop)
    {
        foreach (var join in Of(branch))
            if (join != merge && InLoopBody(join, loop)) return true;
        return false;
    }

    /// <summary>True when <paramref name="merge"/> leads to a shared block of <paramref name="branch"/> in the same turn of
    /// <paramref name="loop"/>. Shared blocks are written before the merge, so it cannot be the merge then: it is one of them
    /// (<c>for (;; step) { if (a) continue; if (b) continue; break; }</c>: the step is shared, and the second if leads to it).</summary>
    public bool MergeLeadsToJoin(BasicBlock branch, BasicBlock merge, Loops<ReversePostOrder, Forwards>.Node loop) =>
        LeadsTo(merge, Of(branch), loop);

    /// <summary>The same for a list of shared blocks.</summary>
    public static bool LeadsTo(BasicBlock merge, IReadOnlyList<BasicBlock> joins, Loops<ReversePostOrder, Forwards>.Node loop)
    {
        if (joins.Count == 0) return false;
        var reached = ReachedForward(merge, loop);
        foreach (var join in joins)
            if (join != merge && reached.Contains(join)) return true;
        return false;
    }

    /// <summary>How many paths run into <paramref name="block"/>, not counting the back edges of a loop.</summary>
    public int WaysIn(BasicBlock block) => _waysIn.TryGetValue(block, out int count) ? count : 0;

    /// <summary>True for a block that is written again on every path that gets to it: it was too small for a flag.</summary>
    public bool IsRepeated(BasicBlock block) => _repeated.Contains(block);

    /// <summary>
    /// The blocks to write once after the arms of <paramref name="branch"/>, which end at <paramref name="merge"/>.
    /// </summary>
    /// <param name="branch">The block that ends in an if or a switch.</param>
    /// <param name="merge">Where the arms meet: written by the caller, not here. Null when they do not meet.</param>
    /// <param name="loop">The innermost loop being written; blocks outside it are its exits, which have their own flags.</param>
    /// <param name="returns">Reachability of the function's blocks.</param>
    public List<BasicBlock> WriteOnce(
        BasicBlock branch,
        BasicBlock? merge,
        Loops<ReversePostOrder, Forwards>.Node? loop,
        StructuredReturnMerge returns) => Select(Of(branch), merge, loop, returns);

    /// <summary>
    /// The same for the code after <paramref name="inner"/>, a loop with several exits: the blocks that more than one of
    /// <paramref name="starts"/> leads to (the first blocks of the exits), before <paramref name="merge"/>.
    /// </summary>
    public List<BasicBlock> WriteOnceAfterLoop(
        Loops<ReversePostOrder, Forwards>.Node inner,
        IReadOnlyList<BasicBlock> starts,
        BasicBlock? merge,
        Loops<ReversePostOrder, Forwards>.Node? enclosing,
        StructuredReturnMerge returns)
    {
        var after = new List<BasicBlock>();
        foreach (var (owner, joins) in _joins)
            if (inner.Contains(owner))
                foreach (var join in joins)
                    if (!inner.Contains(join)) after.Add(join);
        if (after.Count == 0) return after;
        var reached = new Dictionary<BasicBlock, int>();
        foreach (var start in starts)
            foreach (var block in ReachedForward(start, enclosing))
                reached[block] = reached.TryGetValue(block, out int count) ? count + 1 : 1;
        after.RemoveAll(join => !reached.TryGetValue(join, out int count) || count < 2);
        after.Sort((a, b) => _order[a].CompareTo(_order[b]));
        return Select(after, merge, enclosing, returns);
    }

    /// <summary>True when an arm of <paramref name="branch"/> that returns before it gets to <paramref name="merge"/> must not
    /// be written as a guard clause (<c>if (c) { ..; return; }</c> with the other arm after it): it shares a block with the
    /// other arm, and that block would be written in both.</summary>
    public bool GuardWouldCopy(BasicBlock branch, BasicBlock merge, StructuredReturnMerge returns)
    {
        foreach (var join in Select(Of(branch), merge, null, returns))
            if (!returns.Reaches(join, merge)) return true;
        return false;
    }

    List<BasicBlock> Select(
        IReadOnlyList<BasicBlock> joins,
        BasicBlock? merge,
        Loops<ReversePostOrder, Forwards>.Node? loop,
        StructuredReturnMerge returns)
    {
        var result = new List<BasicBlock>();
        foreach (var join in joins)
        {
            if (join == merge) continue;
            if (loop != null)
            {
                if (!InLoopBody(join, loop)) continue;
            }
            else
            {
                // A bare return is one statement; the emitters write it wherever a path gets to it.
                if (StructuredReturnMerge.IsCodeFreeReturnPath(join)) continue;
                bool onlyReturns = merge == null || StructuredReturnMerge.IsCodeFreeReturnPath(merge) || !returns.Reaches(join, merge);
                if (onlyReturns && RepeatIfSmall(join)) continue;
            }
            result.Add(join);
        }
        return result;
    }

    /// <summary>Marks what follows <paramref name="block"/> as repeated if it is small and has no loop.</summary>
    bool RepeatIfSmall(BasicBlock block)
    {
        if (_repeated.Contains(block)) return true;
        var seen = new HashSet<BasicBlock> { block };
        var work = new Stack<BasicBlock>();
        work.Push(block);
        int values = 0;
        while (work.Count > 0)
        {
            var current = work.Pop();
            values += current.Count;
            if (values > SmallReturn || _loopHeaders.Contains(current)) return false;
            foreach (var next in current.Successors)
                if (seen.Add(next)) work.Push(next);
        }
        _repeated.UnionWith(seen);
        return true;
    }

    /// <summary>The blocks <paramref name="start"/> leads to, itself included, within the current turn of
    /// <paramref name="loop"/>.</summary>
    static HashSet<BasicBlock> ReachedForward(BasicBlock start, Loops<ReversePostOrder, Forwards>.Node? loop)
    {
        var seen = new HashSet<BasicBlock>();
        if (loop != null && !InLoopBody(start, loop)) return seen;
        var work = new Stack<BasicBlock>();
        seen.Add(start);
        work.Push(start);
        while (work.Count > 0)
            foreach (var next in work.Pop().Successors)
                if ((loop == null || InLoopBody(next, loop)) && seen.Add(next)) work.Push(next);
        return seen;
    }

    /// <summary>True when <paramref name="block"/> is in <paramref name="loop"/> and not its header.</summary>
    public static bool InLoopBody(BasicBlock block, Loops<ReversePostOrder, Forwards>.Node loop)
    {
        if (!loop.Contains(block)) return false;
        foreach (var header in loop.Headers)
            if (header == block) return false;
        return true;
    }
}
