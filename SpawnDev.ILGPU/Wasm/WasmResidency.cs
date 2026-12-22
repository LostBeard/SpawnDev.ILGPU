using System;
using System.Collections.Generic;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.Wasm
{
    /// <summary>
    /// The buffer ranges a linear memory still holds after the dispatch that used them (serialized dispatch path).
    /// </summary>
    /// <remarks>
    /// A dispatch copies each argument buffer into the linear memory, runs, and copies it back out; a small
    /// launch over a big buffer paid that for every launch (a 64-thread kernel over a 32 MB buffer: 12.6 ms,
    /// SpawnDev.Codecs' VP9 wavefront 81x / 221x slower than WebGPU, 2026-11-17). Instead the copy-out is
    /// deferred: the range stays here, marked dirty, and the next dispatch that uses the same buffer at the same
    /// place skips both its copy-in and the previous copy-out. The bytes go back to the buffer's
    /// SharedArrayBuffer when anything needs them there: a host read or write of the buffer, a device copy, a
    /// dispatch that lays the memory out differently, the pipeline starting (its worker reads the buffers), and
    /// SynchronizeAsync. Only the serialized path keeps ranges here; the pipeline worker keeps its own for one
    /// pipeline (WorkerPool.cs), and this set is written back and emptied when a pipeline starts.
    /// The .NET side is single-threaded and a memory's dispatch window is serialized by its gate, so no lock.
    /// </remarks>
    internal sealed class WasmResidency
    {
        private sealed class Item
        {
            public WasmMemoryBuffer Buffer = null!;
            public int Source, Offset, Length, Hwc;
            public bool Dirty;
        }

        private readonly Func<SharedArrayBuffer?> _memory;
        // the held ranges, at most one per buffer, by buffer; and the buffers whose range is NOT at their home (few: the others stay put when
        // laid out at homes, so a dispatch looks up its own buffers instead of scanning every held range, 2026-12-18: ~1,200 held ranges with homes
        // on cost a serialized dispatch ~0.16 ms in qwen2.5)
        private readonly Dictionary<WasmMemoryBuffer, Item> _items = new();
        private readonly HashSet<WasmMemoryBuffer> _loose = new();
        // the loose items again, sorted by offset: with lazy write-back a model keeps hundreds of them (SpawnDev.ILGPU.ML's Kokoro), and a layout or
        // an overlap test that went through all of them at each dispatch cost ~0.45 ms a dispatch (+31 % a sentence, Tuvok run 256)
        private readonly List<Item> _looseSorted = new();
        private long _maxLooseLength;

        private int LooseLowerBound(long offset)
        {
            int lo = 0, hi = _looseSorted.Count;
            while (lo < hi) { int mid = (lo + hi) >> 1; if (_looseSorted[mid].Offset < offset) lo = mid + 1; else hi = mid; }
            return lo;
        }

        private void LooseAdd(Item it)
        {
            if (!_loose.Add(it.Buffer)) return;
            _looseSorted.Insert(LooseLowerBound(it.Offset), it);
            _maxLooseLength = Math.Max(_maxLooseLength, it.Length);
        }

        private void LooseRemove(Item it)
        {
            if (!_loose.Remove(it.Buffer)) return;
            for (int k = LooseLowerBound(it.Offset); k < _looseSorted.Count && _looseSorted[k].Offset == it.Offset; k++)
                if (_looseSorted[k] == it) { _looseSorted.RemoveAt(k); return; }
            _looseSorted.Remove(it); // not where its offset says (cannot happen: items do not move); keep the list consistent anyway
        }

        /// <summary>Calls <paramref name="add"/> for each loose item overlapping [<paramref name="at"/>, +<paramref name="length"/>).</summary>
        private void LooseOverlapping(long at, long length, List<Item> into)
        {
            for (int k = LooseLowerBound(at - _maxLooseLength); k < _looseSorted.Count && _looseSorted[k].Offset < at + length; k++)
            {
                var it = _looseSorted[k];
                if ((long)it.Offset + it.Length > at) into.Add(it);
            }
        }

        private bool AtHome(Item it) => _homes.TryGetValue(it.Buffer, out var home) && home.Offset == it.Offset && it.Length <= home.Length;

        private void AddItem(Item it)
        {
            _items[it.Buffer] = it;
            if (AtHome(it)) LooseRemove(it); else LooseAdd(it);
            it.Buffer.Residency = this;
        }

        private void RemoveItem(Item it, string why)
        {
            _items.Remove(it.Buffer);
            LooseRemove(it);
            it.Buffer.Residency = null;
            it.Buffer.ResidencyLostWhy = why;
        }

        // ---- homes: a fixed place in this memory per buffer, kept across serialized dispatches ----
        // A buffer laid out at its home finds its bytes still there at its next dispatch, whatever ran in between, unless something evicted
        // it: a model's weights are copied in once instead of at every launch (qwen2.5 0.5B on Wasm copied ~500 MB a token, 2026-12-17).
        // Homes are only positions; whether the bytes there are current is still decided by the held items (_items).
        private sealed class Home { public WasmMemoryBuffer Buffer = null!; public long Offset, Length, LastUse; }
        private readonly Dictionary<WasmMemoryBuffer, Home> _homes = new();
        private readonly List<Home> _byOffset = new(); // sorted by Offset, disjoint
        private long _clock;

        /// <summary>Homes currently assigned (diagnostic).</summary>
        public int HomeCount => _homes.Count;
        /// <summary>Homes evicted to make room (diagnostic, process-wide).</summary>
        public static long Evictions;

        /// <summary>A buffer gets a home once this many serialized dispatches in a row have only READ it (WasmMemoryBuffer.DispatchUses): weights
        /// qualify within a pass; intermediates, also pooled ones written at each reuse, never do. Giving every buffer a home filled the memory to its cap with SpawnDev.ILGPU.ML's ~1,200 Kokoro
        /// intermediates: 794 memory grows and ~700 evictions a sentence, 3.2 -> 21 s (2026-12-18).</summary>
        public const int HomeFromUse = 4;

        /// <summary>
        /// Plans where this dispatch's buffers go. A buffer with a home, or used often enough (<see cref="HomeFromUse"/>), goes to its home: a new one
        /// at the first free place, else in the place of the least recently used homes of buffers not in this dispatch (evicted by
        /// <see cref="Commit"/>), all below <paramref name="budget"/> bytes. The other buffers are packed past every home (<paramref name="homed"/>
        /// false: no home, as before homes). Writes nothing. False when the homes cannot fit: the caller lays everything out packed and calls
        /// <see cref="DropHomes"/> under the memory's gate.
        /// </summary>
        public bool Plan(IReadOnlyList<WasmMemoryBuffer> buffers, long budget, long[] offsets, bool[] homed, out long end) => Plan(buffers, budget, offsets, homed, out end, out _, out _);

        /// <summary>As <see cref="Plan(IReadOnlyList{WasmMemoryBuffer}, long, long[], bool[], out long)"/>; <paramref name="homesTop"/>: the end of every home, where the packed buffers start.</summary>
        public bool Plan(IReadOnlyList<WasmMemoryBuffer> buffers, long budget, long[] offsets, bool[] homed, out long end, out long homesTop, out bool newHomes,
            bool allowNew = true)
        {
            end = 0; homesTop = 0; newHomes = false;
            // the common case once a model runs: every buffer already has its home (no list of homes to build and sort)
            bool allHomed = true;
            for (int i = 0; i < buffers.Count && allHomed; i++)
            {
                if (_homes.TryGetValue(buffers[i], out var h0) && h0.Length == Math.Max(buffers[i].LengthInBytes, 8)) { offsets[i] = h0.Offset; homed[i] = true; }
                else allHomed = false;
            }
            if (allHomed)
            {
                // sorted and disjoint: the last home ends highest
                if (_byOffset.Count > 0) end = _byOffset[_byOffset.Count - 1].Offset + _byOffset[_byOffset.Count - 1].Length;
                homesTop = end;
                return true;
            }
            // the other common case: no buffer here gets a new home (homed weights with intermediates that never qualify, SpawnDev.ILGPU.ML's
            // Kokoro): the homes stay, the others are packed past the highest one. The same layout as below, without a list of every home: with
            // ~580 homes that cost ~0.09 ms a dispatch, Kokoro +6 % with homes on (Tuvok run 241; ResidentBuffers_PooledSentence_Report)
            bool wantsNew = false;
            for (int i = 0; i < buffers.Count && !wantsNew; i++)
                wantsNew = allowNew && buffers[i].DispatchUses >= HomeFromUse
                    && !(_homes.TryGetValue(buffers[i], out var hn) && hn.Length == Math.Max(buffers[i].LengthInBytes, 8));
            if (!wantsNew)
            {
                if (_byOffset.Count > 0) end = _byOffset[_byOffset.Count - 1].Offset + _byOffset[_byOffset.Count - 1].Length;
                homesTop = end;
                for (int i = 0; i < buffers.Count; i++)
                {
                    if (_homes.TryGetValue(buffers[i], out var h) && h.Length == Math.Max(buffers[i].LengthInBytes, 8)) { offsets[i] = h.Offset; homed[i] = true; continue; }
                    homed[i] = false;
                    end = (end + 7) & ~7L;
                    offsets[i] = end;
                    end += Math.Max(buffers[i].LengthInBytes, 8);
                }
                return true;
            }
            var taken = new List<(long From, long To, WasmMemoryBuffer? Owner, long LastUse)>(_byOffset.Count + buffers.Count);
            foreach (var h in _byOffset) taken.Add((h.Offset, h.Offset + h.Length, h.Buffer, h.LastUse));
            var inDispatch = new HashSet<WasmMemoryBuffer>(buffers);
            var placed = new bool[buffers.Count];
            // first the buffers that keep their homes (they must not be planned over)
            for (int i = 0; i < buffers.Count; i++)
            {
                homed[i] = false;
                if (_homes.TryGetValue(buffers[i], out var h) && h.Length == Math.Max(buffers[i].LengthInBytes, 8)) { offsets[i] = h.Offset; placed[i] = true; homed[i] = true; }
            }
            for (int i = 0; i < buffers.Count; i++)
            {
                if (placed[i] || !allowNew || buffers[i].DispatchUses < HomeFromUse) continue;
                long length = Math.Max(buffers[i].LengthInBytes, 8), at;
                // this buffer's old home (another length) is free for the plan
                taken.RemoveAll(t => t.Owner == buffers[i]);
                while ((at = FirstFit(taken, length, budget)) < 0)
                {
                    int oldest = -1;
                    for (int k = 0; k < taken.Count; k++)
                        if (taken[k].Owner != null && !inDispatch.Contains(taken[k].Owner!) && (oldest < 0 || taken[k].LastUse < taken[oldest].LastUse)) oldest = k;
                    if (oldest < 0) return false;
                    taken.RemoveAt(oldest);
                }
                offsets[i] = at;
                placed[i] = true; homed[i] = true; newHomes = true; // a new home (maybe over evicted ones): only Commit may take it
                int slot = 0;
                while (slot < taken.Count && taken[slot].From < at) slot++;
                taken.Insert(slot, (at, at + length, null, long.MaxValue));
            }
            foreach (var t in taken) end = Math.Max(end, t.To);
            homesTop = end;
            // the rest packed past every home
            for (int i = 0; i < buffers.Count; i++)
            {
                if (placed[i]) continue;
                end = (end + 7) & ~7L;
                offsets[i] = end;
                end += Math.Max(buffers[i].LengthInBytes, 8);
            }
            return true;
        }

        private static long FirstFit(List<(long From, long To, WasmMemoryBuffer? Owner, long LastUse)> taken, long length, long budget)
        {
            long at = 0;
            foreach (var t in taken)
            {
                if (at + length <= t.From) break;
                at = Math.Max(at, (t.To + 7) & ~7L);
            }
            return at + length <= budget ? at : -1;
        }

        /// <summary>
        /// Under the memory's gate, before the dispatch's copy-in: gives each buffer its planned home, evicting (writing back first) every home
        /// that overlaps it. Correct whatever changed since <see cref="Plan"/> (another accelerator on the same memory).
        /// </summary>
        public void Commit(IReadOnlyList<WasmMemoryBuffer> buffers, IReadOnlyList<long> offsets, IReadOnlyList<bool> homed)
        {
            long now = ++_clock;
            // packed buffers (no home) must not lie on a home either: the plan put them past every home it knew; one placed since is evicted
            for (int i = 0; i < buffers.Count; i++)
            {
                if (homed[i]) continue;
                long at = offsets[i], length = Math.Max(buffers[i].LengthInBytes, 8);
                if (_homes.TryGetValue(buffers[i], out var own)) Evict(own);
                EvictOverlapping(at, length);
            }
            for (int i = 0; i < buffers.Count; i++)
            {
                if (!homed[i]) continue;
                var b = buffers[i];
                long at = offsets[i], length = Math.Max(b.LengthInBytes, 8);
                if (_homes.TryGetValue(b, out var own))
                {
                    if (own.Offset == at && own.Length == length) { own.LastUse = now; continue; }
                    Evict(own);
                }
                EvictOverlapping(at, length);
                var home = new Home { Buffer = b, Offset = at, Length = length, LastUse = now };
                _homes[b] = home;
                b.HomeOwner = this;
                if (_items.TryGetValue(b, out var heldThere) && AtHome(heldThere)) LooseRemove(heldThere);
                int slot = 0;
                while (slot < _byOffset.Count && _byOffset[slot].Offset < at) slot++;
                _byOffset.Insert(slot, home);
            }
        }

        // the homes overlapping [at, at + length): sorted and disjoint, so from the first one ending past `at` (a scan of every home for each buffer
        // was ~0.008 ms a dispatch with ~580 homes)
        private void EvictOverlapping(long at, long length)
        {
            int k = FirstHomeEndingAfter(at);
            while (k < _byOffset.Count && _byOffset[k].Offset < at + length) { Evict(_byOffset[k]); Evictions++; }
        }

        private void Evict(Home h)
        {
            Flush(h.Buffer, drop: true, "home evicted");
            _homes.Remove(h.Buffer);
            _byOffset.Remove(h);
            if (h.Buffer.HomeOwner == this) h.Buffer.HomeOwner = null;
        }

        /// <summary>
        /// A dispatch laid out at homes is about to go on the pipeline (as its first, or joining it). The worker reads the dispatch's buffers from
        /// their SharedArrayBuffers, copies them to <paramref name="offsets"/> and zeroes [<paramref name="writesFrom"/>, <paramref name="writesTo"/>)
        /// (its own regions, past its buffers): the ranges held for those buffers are written back, and every other held range one of these
        /// places covers is written back and dropped. The rest stay held, dirty: no dispatch of the pipeline touches them, or they would have
        /// been handled when it was posted; whatever else reads or writes a buffer while the pipeline runs flushes that buffer first (host reads,
        /// ordered host writes, device copies). Until 5.4.94 a pipeline start wrote back EVERY held range (SpawnDev.ILGPU.ML's Kokoro: 587 MB a
        /// sentence, Tuvok run 262).
        /// </summary>
        public void BeginPipelined(IReadOnlyList<WasmMemoryBuffer> buffers, IReadOnlyList<int> offsets, long writesFrom, long writesTo)
        {
            for (int i = 0; i < buffers.Count; i++)
            {
                if (!_items.TryGetValue(buffers[i], out var it)) continue;
                WriteBack(it, "a pipelined dispatch reads it");
                // at the same place the worker leaves the buffer's new bytes in the range as well; elsewhere the range would be older than the buffer
                if (it.Offset != offsets[i]) RemoveItem(it, "a pipelined dispatch placed it elsewhere");
            }
            DropOverlapping(buffers, offsets);
            if (writesTo <= writesFrom) return;
            var under = new List<Item>();
            LooseOverlapping(writesFrom, writesTo - writesFrom, under);
            foreach (var it in under) { WriteBack(it, "a pipelined dispatch's regions overlapped it"); RemoveItem(it, "a pipelined dispatch's regions overlapped it"); }
        }

        /// <summary>
        /// A pipelined dispatch is about to place these buffers at these offsets: every held range it overlaps, other than a buffer's own range at
        /// the same place, goes (written back first if dirty). Dropping ALL held ranges whenever a pipelined dispatch planned one new home, as
        /// before, wiped qwen2.5's weights again and again (homes on: ~3,600 copy-ins of homed buffers a run, 2026-12-18).
        /// </summary>
        public void DropOverlapping(IReadOnlyList<WasmMemoryBuffer> buffers, IReadOnlyList<int> offsets)
        {
            List<Item>? drop = null;
            for (int i = 0; i < buffers.Count; i++)
            {
                long at = offsets[i], length = Math.Max(buffers[i].LengthInBytes, 8);
                // ranges at homes: the homes are sorted and disjoint, so only those from the first one ending past `at`
                for (int k = FirstHomeEndingAfter(at); k < _byOffset.Count && _byOffset[k].Offset < at + length; k++)
                {
                    var h = _byOffset[k];
                    if (h.Buffer == buffers[i] && h.Offset == at) continue;
                    if (_items.TryGetValue(h.Buffer, out var it) && it.Offset < at + length && at < it.Offset + it.Length) (drop ??= new()).Add(it);
                }
                var hits = new List<Item>();
                LooseOverlapping(at, length, hits);
                foreach (var it in hits)
                {
                    if (it.Buffer == buffers[i] && it.Offset == at) continue;
                    (drop ??= new()).Add(it);
                }
            }
            if (drop == null) return;
            foreach (var it in drop)
                if (_items.TryGetValue(it.Buffer, out var held) && held == it) { WriteBack(it, "a pipelined dispatch overlapped it"); RemoveItem(it, "a pipelined dispatch overlapped it"); }
        }

        private int FirstHomeEndingAfter(long at)
        {
            int lo = 0, hi = _byOffset.Count;
            while (lo < hi) { int mid = (lo + hi) >> 1; if (_byOffset[mid].Offset + _byOffset[mid].Length <= at) lo = mid + 1; else hi = mid; }
            return lo;
        }

        /// <summary>Forgets every home, writing held ranges back first (a packed layout overlaps them).</summary>
        public void DropHomes(string why = "packed layout (homes dropped)")
        {
            FlushAll(drop: true, why);
            foreach (var h in _byOffset) if (h.Buffer.HomeOwner == this) h.Buffer.HomeOwner = null;
            _homes.Clear();
            _byOffset.Clear();
        }

        public WasmResidency(Func<SharedArrayBuffer?> memory) => _memory = memory;

        /// <summary>Ranges currently held (diagnostic).</summary>
        public int Count => _items.Count;

        /// <summary>Copy-ins skipped because the range was still in place (diagnostic, process-wide).</summary>
        public static long Hits;
        /// <summary>Deferred copy-outs performed (diagnostic, process-wide).</summary>
        public static long WriteBacks;

        // Write-backs by cause: count and bytes (diagnostic, process-wide; WasmAccelerator.ResidencyDiagnostic). Which ones are needed is the
        // question for writing back lazily (2026-12-21: ~75 % of "held ranges" time in a Kokoro-like chain)
        private static readonly Dictionary<string, (long Count, long Bytes)> s_writeBackWhy = new();
        internal static Dictionary<string, (long Count, long Bytes)> WriteBackWhyCounts() { lock (s_writeBackWhy) return new(s_writeBackWhy); }

        private void WriteBack(Item it, string why)
        {
            if (!it.Dirty) return;
            it.Dirty = false;
            // A host write that reached the buffer while the range was here wins, as the immediate copy-out
            // skipped such a buffer (HostWriteCounter check, the 2026-05-03 copy-out race).
            if (it.Buffer.IsReleased || it.Buffer.HostWriteCounter != it.Hwc)
                return;
            var memory = _memory();
            if (memory == null) return;
            long prof = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            using var src = new Uint8Array(memory, it.Offset, it.Length);
            using var dst = new Uint8Array(it.Buffer.RawSharedBuffer, it.Source, it.Length);
            dst.JSRef!.CallVoid("set", src);
            WriteBacks++;
            lock (s_writeBackWhy) { var c = s_writeBackWhy.GetValueOrDefault(why); s_writeBackWhy[why] = (c.Count + 1, c.Bytes + it.Length); }
            if (prof != 0) { WasmDispatchProfile.Add(ref WasmDispatchProfile.WriteBackTicks, prof); WasmDispatchProfile.WriteBackBytes += it.Length; }
        }

        /// <summary>
        /// Writes <paramref name="buffer"/>'s range back to its SharedArrayBuffer if it is dirty here; with
        /// <paramref name="drop"/> also forgets it (the caller is about to change the SharedArrayBuffer).
        /// </summary>
        public void Flush(WasmMemoryBuffer buffer, bool drop, string why = "host write or device copy")
        {
            if (!_items.TryGetValue(buffer, out var it)) return;
            WriteBack(it, drop ? why : "host read");
            if (drop) RemoveItem(it, why);
        }

        /// <summary>
        /// A device copy is about to write [<paramref name="at"/>, +<paramref name="length"/>) of <paramref name="buffer"/>: when its held range
        /// covers that, writes the range back (so the buffer is current) and keeps it, true; the caller then writes the same bytes to the buffer
        /// and to the range (<see cref="CopyIntoHeld"/>). Dropping it instead copied the whole of qwen2.5's KV cache in again after each token's
        /// append (homes on: ~64 copy-ins a token, 2026-12-18).
        /// </summary>
        public bool PrepareCopyInto(WasmMemoryBuffer buffer, long at, long length)
        {
            if (!_items.TryGetValue(buffer, out var it) || at < it.Source || at + length > (long)it.Source + it.Length || _memory() == null) return false;
            WriteBack(it, "device copy into it");
            return true;
        }

        /// <summary>Writes <paramref name="bytes"/>, already in <paramref name="buffer"/> at <paramref name="at"/>, to its held range as well.</summary>
        public void CopyIntoHeld(WasmMemoryBuffer buffer, long at, Uint8Array bytes)
        {
            var it = _items[buffer];
            using var dst = new Uint8Array(_memory()!, it.Offset + (int)(at - it.Source), bytes.Length);
            dst.JSRef!.CallVoid("set", bytes);
        }

        /// <summary>Forgets <paramref name="buffer"/> without writing it back (the buffer is being released).</summary>
        public void Forget(WasmMemoryBuffer buffer)
        {
            if (_items.TryGetValue(buffer, out var it)) RemoveItem(it, "released");
            buffer.Residency = null;
            if (_homes.Remove(buffer, out var h)) _byOffset.Remove(h);
            if (buffer.HomeOwner == this) buffer.HomeOwner = null;
        }

        /// <summary>Writes every dirty range back; with <paramref name="drop"/> also forgets them all.</summary>
        public void FlushAll(bool drop, string why = "all dropped")
        {
            foreach (var it in _items.Values)
                WriteBack(it, drop ? why : "after a sync (idle)");
            if (!drop) return;
            foreach (var it in _items.Values)
            {
                it.Buffer.Residency = null;
                it.Buffer.ResidencyLostWhy = why;
            }
            _items.Clear();
            _loose.Clear();
            _looseSorted.Clear();
        }

        /// <summary>
        /// Start of a serialized dispatch: which of its ranges are already in place (copy-in skipped), after
        /// writing back and forgetting every held range it does not reuse at the same place (its zeroing and
        /// copy-ins may overwrite them). A buffer in <paramref name="forceMiss"/> (read from a host-write
        /// snapshot) is never a hit.
        /// </summary>
        public bool[] BeginDispatch(
            IReadOnlyList<WasmMemoryBuffer> buffers, IReadOnlyList<(int Source, int Offset, int Length)> ranges,
            ISet<int>? forceMiss, bool keepOthers = false, long writesFrom = 0, long writesTo = long.MaxValue)
        {
            var hit = new bool[buffers.Count];
            var inDispatch = new HashSet<WasmMemoryBuffer>(buffers);
            // this dispatch's own buffers: a hit when held at the same place, unchanged
            for (int i = 0; i < buffers.Count; i++)
            {
                if (!_items.TryGetValue(buffers[i], out var it)) continue;
                var r = ranges[i];
                if (r.Source == it.Source && r.Offset == it.Offset && r.Length == it.Length
                    && it.Buffer.HostWriteCounter == it.Hwc && !(forceMiss?.Contains(i) ?? false))
                {
                    hit[i] = true;
                    Hits++;
                    continue;
                }
                WriteBack(it, "own range not in place");
                RemoveItem(it, r.Offset != it.Offset ? "laid out elsewhere" : r.Source != it.Source || r.Length != it.Length ? "another range of it"
                    : it.Buffer.HostWriteCounter != it.Hwc ? "host wrote it" : "read from a host-write snapshot");
            }
            // the others: laid out at homes (Commit evicted every home this dispatch overlaps, and the dispatch's own regions start past every home),
            // a range held AT its buffer's home is untouched. One held elsewhere (left by a packed layout, or a buffer without a home) goes back to its
            // buffer only when this dispatch writes over it: its own ranges, or [writesFrom, writesTo) (scratch, struct, shared, barrier; with homes
            // the gaps below are not zeroed). Writing back every such range at every dispatch was ~75 % of the residency time of a model-like chain:
            // a pooled intermediate went back to its buffer at the next dispatch and was copied in again later (2026-12-21, 1,200 MB a sentence,
            // ResidentBuffers_PooledSentence_Report). Packed, every other held range goes (the zeroing covers the gaps).
            List<WasmMemoryBuffer> others;
            if (keepOthers)
            {
                // only the loose items under what this dispatch writes (a binary search per region, not a pass over every held range)
                var under = new List<Item>();
                foreach (var r in ranges) if (r.Length > 0) LooseOverlapping(r.Offset, r.Length, under);
                if (writesTo > writesFrom) LooseOverlapping(writesFrom, writesTo - writesFrom, under);
                others = new List<WasmMemoryBuffer>(under.Count);
                foreach (var it0 in under) others.Add(it0.Buffer);
            }
            else others = new List<WasmMemoryBuffer>(_items.Keys);
            foreach (var b in others)
            {
                if (inDispatch.Contains(b) || !_items.TryGetValue(b, out var it)) continue;
                WriteBack(it, keepOthers ? "serialized dispatch (other, not at its home)" : "serialized dispatch laid out packed (other)");
                RemoveItem(it, keepOthers ? "serialized dispatch (not at its home)" : "serialized dispatch laid out packed");
            }
            return hit;
        }

        /// <summary>The range of <paramref name="buffer"/> held in the memory, if any (where it sits and which part of the buffer it holds).</summary>
        public bool TryGetHeld(WasmMemoryBuffer buffer, out int source, out int offset, out int length)
        {
            if (_items.TryGetValue(buffer, out var it)) { source = it.Source; offset = it.Offset; length = it.Length; return true; }
            source = offset = length = 0; return false;
        }

        /// <summary>The end of the highest range held away from a home (0: none).</summary>
        public long LooseTop
        {
            get
            {
                long top = 0;
                // sorted by offset: the highest end is among the last items (any item starting within the longest length of the last)
                for (int k = _looseSorted.Count - 1; k >= 0; k--)
                {
                    var it = _looseSorted[k];
                    top = Math.Max(top, (long)it.Offset + it.Length);
                    if (it.Offset + _maxLooseLength <= top) break;
                }
                return top;
            }
        }

        /// <summary>
        /// The first 8-aligned place at or past <paramref name="from"/> for <paramref name="length"/> bytes that overlaps neither a range held away from a
        /// home nor one of <paramref name="taken"/>; after <paramref name="maxScan"/> held ranges in the way, past all of them.
        /// </summary>
        public long FirstFitAroundLoose(long from, long length, List<(long From, long To)> taken, int maxScan = 64)
        {
            long at = (from + 7) & ~7L;
            int k = LooseLowerBound(at - _maxLooseLength), scanned = 0;
            while (true)
            {
                bool moved = false;
                foreach (var t in taken) if (at < t.To && t.From < at + length) { at = (t.To + 7) & ~7L; moved = true; }
                while (k < _looseSorted.Count && (long)_looseSorted[k].Offset + _looseSorted[k].Length <= at) k++;
                if (k < _looseSorted.Count && _looseSorted[k].Offset < at + length)
                {
                    if (++scanned > maxScan) { at = Math.Max(at, (LooseTop + 7) & ~7L); k = _looseSorted.Count; moved = true; }
                    else { at = Math.Max(at, ((long)_looseSorted[k].Offset + _looseSorted[k].Length + 7) & ~7L); k++; moved = true; }
                }
                if (!moved) return at;
            }
        }

        /// <summary>
        /// End of a serialized dispatch: its ranges are held here instead of being copied out, dirty unless the dispatch provably did not
        /// write them (<paramref name="clean"/>, WasmParamAccess) and they were not dirty already. A buffer in <paramref name="exclude"/> is not
        /// held (its copy-out was skipped for a host write or a snapshot read, as before).
        /// </summary>
        public void EndDispatch(
            IReadOnlyList<WasmMemoryBuffer> buffers, IReadOnlyList<(int Source, int Offset, int Length)> ranges,
            IReadOnlyList<int> hwcAtCopyIn, ISet<int> exclude, ISet<int>? clean = null)
        {
            for (int i = 0; i < buffers.Count; i++)
            {
                var buf = buffers[i];
                var r = ranges[i];
                // forget whatever was held for this buffer (a hit is replaced by its new state; a hit that was dirty stays dirty)
                bool wasDirty = false;
                if (_items.TryGetValue(buf, out var old))
                {
                    if (old.Dirty && old.Source == r.Source && old.Offset == r.Offset && old.Length == r.Length) wasDirty = true;
                    RemoveItem(old, "replaced");
                }
                if (exclude.Contains(i) || r.Length <= 0 || buf.IsReleased)
                {
                    buf.ResidencyLostWhy = "not held after its dispatch (host write or snapshot)";
                    continue;
                }
                bool dirty = wasDirty || clean == null || !clean.Contains(i);
                AddItem(new Item { Buffer = buf, Source = r.Source, Offset = r.Offset, Length = r.Length, Hwc = hwcAtCopyIn[i], Dirty = dirty });
            }
        }
    }
}
