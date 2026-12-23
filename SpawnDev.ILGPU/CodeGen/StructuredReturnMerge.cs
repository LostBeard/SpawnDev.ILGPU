using System.Collections.Generic;
using ILGPU.IR;
using ILGPU.IR.Values;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// Where the two arms of a function-level if/else converge when one of them can <c>return</c> early, for the
/// structured WGSL and GLSL emitters.
/// </summary>
/// <remarks>
/// 🔴 An early <c>return</c> inside an arm stops the code after the if/else from post-dominating the branch, so the
/// branch's immediate post-dominator is the function's exit block. Using the exit as the merge makes each arm emit
/// everything up to the end of the function: for
/// <c>if (a || b) { o = Atomic.Add(..); if (o + n &gt; len) { Atomic.Add(.., -n); return; } write(o); }</c>
/// repeated N times, the rest of the kernel was emitted three times per block (the then-arm, the re-emitted shared
/// body of the <c>||</c>, and the overflow if's else-arm) - 3^N. AubsCraft's 6-face LOD mesh kernel never finished
/// compiling (one core spinning, 4 faces already 10 MB of WGSL, 2026-10-02). 4.9.15 compiled it in 232 ms; it hangs
/// from 4.10.0 on (at that release the inliner's cumulative budget dropping 16384 -> 2048 exposed the shape; at
/// 5.3.x it blows up with either budget). GLSL had the same walker shape (same 3^N) and also dropped every early
/// return after the first, because the shared exit block was "visited" once emitted.
/// A path that returns is a dead end in structured code - WGSL can <c>return</c> from any depth - so the merge is the
/// first block both arms reach such that every path from either arm that avoids it ends in a <c>return</c> without
/// touching the code that follows it.
/// </remarks>
public sealed class StructuredReturnMerge
{
    // Reachability per block, cached as a bit set over dense block indices (assigned here as blocks are first seen).
    // It was a HashSet<BasicBlock> per block: N sets of up to N blocks each, held for the whole function - 7.4 GB
    // allocated for the ~17,000 blocks of SpawnDev.Codecs' Vp8EntropyStepKernel, and the browser ran out of memory
    // (2026-10-25). Order-sensitive callers walk the blocks again (ReachableInclusiveInOrder): same order as before.
    readonly Dictionary<BasicBlock, BlockBits> _reachable = new();
    readonly Dictionary<BasicBlock, int> _index = new();

    sealed class BlockBits
    {
        public ulong[] Words = System.Array.Empty<ulong>();
        public int Count;

        /// <summary>Adds the index; false when it was already there.</summary>
        public bool Add(int index)
        {
            int word = index >> 6;
            if (word >= Words.Length) System.Array.Resize(ref Words, System.Math.Max(word + 1, Words.Length * 2));
            ulong bit = 1UL << (index & 63);
            if ((Words[word] & bit) != 0) return false;
            Words[word] |= bit;
            Count++;
            return true;
        }

        public bool Contains(int index)
        {
            int word = index >> 6;
            return word < Words.Length && (Words[word] & (1UL << (index & 63))) != 0;
        }
    }

    int IndexOf(BasicBlock block)
    {
        if (!_index.TryGetValue(block, out int index))
        {
            index = _index.Count;
            _index.Add(block, index);
        }
        return index;
    }

    bool InReachable(BasicBlock from, BasicBlock block)
    {
        // Computing the set first indexes every block it holds; a block still without an index is not in it.
        var reachable = Reachable(from);
        return _index.TryGetValue(block, out int index) && reachable.Contains(index);
    }

    /// <summary>
    /// The return-aware merge of the arms <paramref name="a"/> and <paramref name="b"/>, not past
    /// <paramref name="stop"/> (the enclosing region's end; null at the top level): the earliest block that every
    /// path from both arms either passes through or avoids by returning. Null when there is none.
    /// </summary>
    public BasicBlock? FindMerge(BasicBlock a, BasicBlock b, BasicBlock? stop)
    {
        // A region that ends at the function's bare exit (a code-free return path) ends where every path returns: nothing
        // lies past it, so reaching it IS returning, as at the top level. Taken as a region end, every early return
        // "skipped the merge", no merge was found, and each arm emitted the rest of the function up to the exit: after a
        // loop with a `return` in it (its exits dispatched as `if (flag == 0) { rest } else { return path }`, region end =
        // the exit), N later early returns repeated the tail per arm. Geordi, 2026-12-07: 5.4k -> 48k characters of WGSL;
        // Codecs' Opus AssembleKernel 437k vs 24k with one exit (BackendTestBase.EarlyReturnDuplication).
        if (stop != null && IsCodeFreeReturnPath(stop)) stop = null;
        // Reachable from EITHER arm: an arm whose every path returns never reaches the merge at all
        // (`if (fits) { write } else { undo; return; }` merges at the write arm's own block).
        var common = new List<BasicBlock>();
        var inCommon = new HashSet<BasicBlock>();
        foreach (var m in ReachableInclusiveInOrder(a))
            if (inCommon.Add(m)) common.Add(m);
        foreach (var m in ReachableInclusiveInOrder(b))
            if (inCommon.Add(m)) common.Add(m);
        // A return path is a dead end, never a merge.
        common.RemoveAll(m => IsReturn(m) || IsCodeFreeReturnPath(m));
        if (stop != null)
        {
            // Nothing past the enclosing region's end: its caller owns that code.
            common.RemoveAll(m => m != stop && InReachable(stop, m));
        }
        if (common.Count == 0) return null;

        // The earliest merge reaches every later one, so it has the largest reachable set: test in that order and
        // stop at the first block that really is a merge. The block itself counts: a loop header reaches itself, and without
        // that it tied with the block in front of the loop, which then ended up in both arms.
        var candidates = common;
        candidates.Sort((x, y) => ReachableInclusiveCount(y).CompareTo(ReachableInclusiveCount(x)));
        foreach (var m in candidates)
            if (AllPathsMeetOrReturn(a, m, stop) && AllPathsMeetOrReturn(b, m, stop))
                return m;
        return null;
    }

    int ReachableInclusiveCount(BasicBlock block) => Reachable(block).Count + (InReachable(block, block) ? 0 : 1);

    /// <summary>True when every path from <paramref name="start"/> either passes through <paramref name="merge"/> or
    /// ends in a return without entering the code that follows <paramref name="merge"/> or leaving through
    /// <paramref name="stop"/>.</summary>
    bool AllPathsMeetOrReturn(BasicBlock start, BasicBlock merge, BasicBlock? stop)
    {
        if (start == merge) return true;
        var seen = new HashSet<BasicBlock> { start };
        var work = new Stack<BasicBlock>();
        work.Push(start);
        while (work.Count > 0)
        {
            var block = work.Pop();
            // Reaching the region's end, or code the merge leads to, means this path skipped the merge.
            if (block == stop) return false;
            // Only a CODE-FREE return path (phi blocks + a bare return) may be shared with the code after the merge:
            // emitting it again in this arm is just a `return`. An exit block with real code (a kernel's final
            // Group.Barrier()) is where both arms genuinely meet - copying it into one arm duplicates the code and
            // puts a barrier in non-uniform control flow (WGSL rejects that: CrossGroupScanReuseDetector, 2026-10-02).
            if (InReachable(merge, block) && !IsCodeFreeReturnPath(block)) return false;
            foreach (var succ in block.Successors)
                if (succ != merge && seen.Add(succ)) work.Push(succ);
        }
        return true;
    }

    static bool IsReturn(BasicBlock block) => block.Terminator is ReturnTerminator;

    /// <summary>True when <paramref name="to"/> is <paramref name="from"/> or reachable from it. An arm that cannot
    /// reach its merge only returns: the emitters write it as a guard clause (<c>if (c) { ...; return; }</c>) and keep
    /// the other arm at the enclosing scope, because that arm dominates everything after the merge and its
    /// declarations (a local array, a let binding) must stay visible there.</summary>
    public bool Reaches(BasicBlock from, BasicBlock to) => from == to || InReachable(from, to);

    /// <summary>The blocks of a guard clause's returning arm: <paramref name="returningArm"/> and everything it reaches.
    /// None of them reaches the merge, so the region is a dead end and may be emitted again for another branch that
    /// enters it - the second test of <c>if (a || b) { ..; return; }</c> jumps into the SAME returning block the first
    /// test's guard already emitted. The emitters un-visit this region before each guard; skipping it as "visited" left
    /// that guard empty and the thread ran on past the return (PointerAlias_ViewStoredInTwoBranches, 2026-10-02).</summary>
    public IEnumerable<BasicBlock> ReturningRegion(BasicBlock returningArm) => ReachableInclusiveInOrder(returningArm);

    /// <summary>True when <paramref name="block"/> is a bare return path: phi-only blocks joined by unconditional
    /// branches, ending in a return block with no code of its own. Emitting it again is just a <c>return</c>.</summary>
    public static bool IsCodeFreeReturnPath(BasicBlock block)
    {
        var current = block;
        for (int limit = 16; current != null && limit-- > 0;)
        {
            foreach (var entry in current)
                if (entry.Value is not PhiValue) return false;
            if (current.Terminator is ReturnTerminator) return true;
            if (current.Terminator is UnconditionalBranch ub) current = ub.Target;
            else return false;
        }
        return false;
    }

    /// <summary><paramref name="start"/> and every block it reaches, in discovery order followed by
    /// <paramref name="start"/> (unless it reaches itself) - the enumeration order of the former cached HashSet.</summary>
    List<BasicBlock> ReachableInclusiveInOrder(BasicBlock start)
    {
        var order = ReachableInOrder(start, out var seen);
        if (!seen.Contains(start)) order.Add(start);
        return order;
    }

    /// <summary>Blocks reachable from <paramref name="start"/> through at least one edge, in discovery order.</summary>
    static List<BasicBlock> ReachableInOrder(BasicBlock start, out HashSet<BasicBlock> seen)
    {
        seen = new HashSet<BasicBlock>();
        var order = new List<BasicBlock>();
        var work = new Stack<BasicBlock>();
        foreach (var succ in start.Successors)
            if (seen.Add(succ)) { order.Add(succ); work.Push(succ); }
        while (work.Count > 0)
            foreach (var succ in work.Pop().Successors)
                if (seen.Add(succ)) { order.Add(succ); work.Push(succ); }
        return order;
    }

    /// <summary>Blocks reachable from <paramref name="start"/> through at least one edge (cached per block, as bits).</summary>
    BlockBits Reachable(BasicBlock start)
    {
        if (_reachable.TryGetValue(start, out var cached)) return cached;
        // The set itself is the visited set; the work stack is reused, so a miss allocates only the bits.
        var bits = new BlockBits();
        var work = _work;
        work.Clear();
        foreach (var succ in start.Successors)
            if (bits.Add(IndexOf(succ))) work.Push(succ);
        while (work.Count > 0)
            foreach (var succ in work.Pop().Successors)
                if (bits.Add(IndexOf(succ))) work.Push(succ);
        _reachable[start] = bits;
        return bits;
    }

    readonly Stack<BasicBlock> _work = new();
}
