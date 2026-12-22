// ---------------------------------------------------------------------------------------
//                                 SpawnDev.ILGPU.Wasm
//              SIMD within one thread: four neighbouring statements, one v128
// ---------------------------------------------------------------------------------------
//
// WHY. kernel_simd (WasmSimdKernelEmitter.cs) runs four THREADS at once. A kernel written for a CPU works on a small block of
// its own instead: c0 += x * b[w]; c1 += x * b[w + 1]; c2 += ... (SpawnDev.ILGPU.ML's matrix multiply and convolution). Four such
// statements are one f32x4 operation, and nothing joined them.
//
// WHAT. Superword-level parallelism, seeded by loops. Four f32 phis of one loop header whose next values are the same
// expression over four consecutive elements become one v128 phi; the expression is followed down to
//   - the same add / sub / mul / div / multiply-add on every lane, operand by operand,
//   - loads of four consecutive elements of one view, all in one block with nothing between them that can write memory,
//   - one value used by all four lanes (a splat), or four equal constants,
//   - the phis themselves.
// Anything else and the four stay scalar: a group is taken whole or not at all.
//
// EXACT. Each lane does the same IEEE operations in the same order as the scalar code, and a multiply-add stays a multiply then an
// add, as in GenerateCode(TernaryArithmeticValue): the results are the same bits.
//
// WHERE. Functions with structured control flow (no barriers), when the module may hold v128 (EffectiveWasmSimd; part of the
// artifact key as wasm:simd; this pass is wasm:slp). A packed value has no local of its own; a scalar use outside the packs reads its lane (SlpUse).

using System.Collections.Generic;
using System.Linq;
using global::ILGPU;
using global::ILGPU.IR;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;

namespace SpawnDev.ILGPU.Wasm.Backend
{
    public partial class WasmBackend
    {
        /// <summary>
        /// Joins four neighbouring f32 statements of a loop body into one v128 operation (see WasmSlp.cs). On by default; a switch for
        /// tests and measurements. Off gives the code of 5.4.81.
        /// </summary>
        public static bool WithinThreadSimd { get; set; } = true;

        /// <summary>The same kernel with and without the joined statements, or the item loop in its module, is two kernels.</summary>
        public override int KernelCacheVariant => (WithinThreadSimd ? 0 : 1) | (KernelLoopInModule ? 0 : 2);

        /// <summary>How many groups of four were joined so far (all compiled functions, for tests).</summary>
        public static int WithinThreadSimdPackCount { get; internal set; }
    }

    public partial class WasmKernelFunctionGenerator
    {
        private enum SlpKind : byte { Phi, Operation, Load, Splat }

        private sealed class SlpPack
        {
            public SlpKind Kind;
            public Value[] Lanes = System.Array.Empty<Value>();
            /// <summary>The operand packs of an operation.</summary>
            public SlpPack[] Operands = System.Array.Empty<SlpPack>();
            /// <summary>Phi: the pack of the next values, and the block its back edge comes from.</summary>
            public SlpPack? Next;
            public BasicBlock? BackEdge;
            /// <summary>The member whose place in the block the v128 operation takes (the last of the four).</summary>
            public Value? Last;
            /// <summary>The v128 local, once allocated.</summary>
            public uint? Local;
        }

        /// <summary>The pack and lane of each packed value; null when nothing is packed in this function.</summary>
        private Dictionary<Value, (SlpPack Pack, int Lane)>? _slpLanes;
        /// <summary>Packed values whose scalar local holds the lane on the path being emitted.</summary>
        private readonly HashSet<Value> _slpExtracted = new();

        // ---------------------------------------------------------------- analysis

        /// <summary>Finds the packs of this function. Emits nothing.</summary>
        private void AnalyzeSlp(List<BasicBlock> blocks, bool[] isLoopHeader)
        {
            _slpLanes = null;
            _slpExtracted.Clear();
            if (!WasmBackend.EffectiveWasmSimd || !WasmBackend.WithinThreadSimd || _hasBarriers)
                return;

            var order = new Dictionary<BasicBlock, int>();
            for (int b = 0; b < blocks.Count; b++) order[blocks[b]] = b;
            var position = new Dictionary<Value, int>();
            var lanes = new Dictionary<Value, (SlpPack, int)>();
            for (int b = 0; b < blocks.Count; b++)
            {
                if (!isLoopHeader[b]) continue;
                // Loop-carried f32 values with one entry edge and one back edge, by the elements their next values load.
                var candidates = new List<(string Shape, List<long> Offsets, PhiValue Phi, BasicBlock Back)>();
                foreach (var entry in blocks[b])
                {
                    if (entry.Value is not PhiValue phi || phi.BasicValueType != BasicValueType.Float32 || phi.Count != 2) continue;
                    if (!order.TryGetValue(phi.Sources[0], out int s0) || !order.TryGetValue(phi.Sources[1], out int s1)) continue;
                    int back = s0 >= b ? 0 : 1;
                    if ((s0 >= b) == (s1 >= b)) continue;
                    var offsets = new List<long>();
                    var shape = SlpShape(phi[back].Resolve(), phi, offsets, 0);
                    if (WasmBackend.VerboseLogging)
                        WasmBackend.Log($"[Wasm-SLP] '{Method.Name}' phi {phi.Id}: next {phi[back].Resolve()} shape {shape ?? "none"} offsets {string.Join(",", offsets)}");
                    if (shape != null && offsets.Count > 0) candidates.Add((shape, offsets, phi, phi.Sources[back]));
                }
                foreach (var group in candidates.GroupBy(c => c.Shape + "|" + order[c.Back]))
                {
                    // all offsets, not the first: in x[k] * b[w + 3] the first load is the factor every lane shares
                    var sorted = group.OrderBy(c => c.Offsets, Comparer<List<long>>.Create((x, y) =>
                    {
                        for (int o = 0; o < x.Count && o < y.Count; o++) if (x[o] != y[o]) return x[o].CompareTo(y[o]);
                        return x.Count.CompareTo(y.Count);
                    })).ToList();
                    for (int i = 0; i + 4 <= sorted.Count;)
                    {
                        if (TrySlpLoop(sorted.GetRange(i, 4).Select(c => c.Phi).ToArray(), sorted[i].Back, position, lanes)) i += 4;
                        else i++;
                    }
                }
            }
            if (lanes.Count == 0) return;
            _slpLanes = lanes;
        }

        /// <summary>
        /// A text that is equal for expressions that differ only in which element (offset) they load, with the offsets of their loads;
        /// null when the expression holds something that cannot be packed. Only groups the candidates: <see cref="SlpGrow"/> decides.
        /// </summary>
        private static string? SlpShape(Value v, PhiValue self, List<long> offsets, int depth)
        {
            if (depth > 24) return null;
            if (v == self) return "phi";
            switch (v)
            {
                case Load load when SlpElement(load, out var view, out var index, out long offset):
                    offsets.Add(offset);
                    return $"[{view!.Id}:{index?.Id.ToString() ?? "-"}]";
                case BinaryArithmeticValue b when SlpOpcode(b) != 0:
                {
                    var l = SlpShape(b.Left.Resolve(), self, offsets, depth + 1);
                    var r = l == null ? null : SlpShape(b.Right.Resolve(), self, offsets, depth + 1);
                    return r == null ? null : $"({b.Kind} {l} {r})";
                }
                case TernaryArithmeticValue t when SlpMultiplyAdd(t):
                {
                    var x = SlpShape(t.First.Resolve(), self, offsets, depth + 1);
                    var y = x == null ? null : SlpShape(t.Second.Resolve(), self, offsets, depth + 1);
                    var z = y == null ? null : SlpShape(t.Third.Resolve(), self, offsets, depth + 1);
                    return z == null ? null : $"(fma {x} {y} {z})";
                }
                case PrimitiveValue p when p.BasicValueType == BasicValueType.Float32:
                    return $"#{p.RawValue}";
                default:
                    return v.BasicValueType == BasicValueType.Float32 ? $"v{v.Id}" : null;
            }
        }

        private static bool SlpMultiplyAdd(TernaryArithmeticValue t) =>
            t.BasicValueType == BasicValueType.Float32
            && t.Kind is TernaryArithmeticKind.MultiplyAdd or TernaryArithmeticKind.MultiplyAddEstimate;

        private static uint SlpOpcode(BinaryArithmeticValue b) => b.BasicValueType != BasicValueType.Float32 ? 0u : b.Kind switch
        {
            BinaryArithmeticKind.Add => WasmOpCodes.F32x4Add,
            BinaryArithmeticKind.Sub => WasmOpCodes.F32x4Sub,
            BinaryArithmeticKind.Mul => WasmOpCodes.F32x4Mul,
            BinaryArithmeticKind.Div => WasmOpCodes.F32x4Div,
            _ => 0u,
        };

        /// <summary>
        /// An f32 load of element <paramref name="index"/> + <paramref name="offset"/> of <paramref name="view"/> (index null: a constant
        /// element). The sum is an i32: four consecutive ones can only wrap past int.MaxValue, where no element exists.
        /// </summary>
        private static bool SlpElement(Load load, out Value? view, out Value? index, out long offset)
        {
            view = null; index = null; offset = 0;
            if (load.BasicValueType != BasicValueType.Float32 || load.Source.Resolve() is not LoadElementAddress lea) return false;
            if (lea.Type is not AddressSpaceType { ElementType: PrimitiveType { BasicValueType: BasicValueType.Float32 } }) return false;
            view = lea.Source.Resolve();
            index = lea.Offset.Resolve();
            for (int depth = 0; depth < 8 && index != null; depth++)
            {
                if (index is PrimitiveValue constant) { offset += SlpInteger(constant); index = null; break; }
                if (index is ConvertValue { Value: var inner } convert && SlpIsInteger(convert.BasicValueType) && SlpIsInteger(inner.Resolve().BasicValueType)
                    && (convert.Flags & ConvertFlags.SourceUnsigned) == 0 && (convert.Flags & ConvertFlags.TargetUnsigned) == 0)
                {
                    index = inner.Resolve();
                    continue;
                }
                if (index is BinaryArithmeticValue { Kind: BinaryArithmeticKind.Add } sum)
                {
                    if (sum.Right.Resolve() is PrimitiveValue right) { offset += SlpInteger(right); index = sum.Left.Resolve(); continue; }
                    if (sum.Left.Resolve() is PrimitiveValue left) { offset += SlpInteger(left); index = sum.Right.Resolve(); continue; }
                }
                break;
            }
            return true;
        }

        private static bool SlpIsInteger(BasicValueType t) => t is BasicValueType.Int32 or BasicValueType.Int64;

        private static long SlpInteger(PrimitiveValue p) => p.BasicValueType == BasicValueType.Int64 ? p.Int64Value : p.Int32Value;

        private bool TrySlpLoop(PhiValue[] phis, BasicBlock back, Dictionary<Value, int> position, Dictionary<Value, (SlpPack, int)> lanes)
        {
            var trial = new Dictionary<Value, (SlpPack, int)>();
            var seed = new SlpPack { Kind = SlpKind.Phi, Lanes = phis, BackEdge = back };
            foreach (var p in phis) if (lanes.ContainsKey(p)) return false;
            for (int k = 0; k < 4; k++) trial[phis[k]] = (seed, k);
            var next = new Value[4];
            for (int k = 0; k < 4; k++) next[k] = phis[k][phis[k].Sources[0] == back ? 0 : 1].Resolve();
            seed.Next = SlpGrow(next, position, lanes, trial, 0);
            // the next values must be computed (not the phis themselves, and not one shared value)
            if (seed.Next == null || seed.Next.Kind is SlpKind.Phi or SlpKind.Splat) return false;

            // A scalar use in the same block BEFORE the v128 exists would read a lane that is not there yet.
            foreach (var (value, (pack, _)) in trial)
            {
                if (pack.Kind == SlpKind.Phi) continue;
                int at = position[pack.Last!];
                foreach (var use in value.Uses)
                {
                    var user = use.Resolve();
                    if (trial.TryGetValue(user, out var to) || lanes.TryGetValue(user, out to))
                    {
                        // lane to lane is in order by construction; as a splat (packed later than the pack that uses it) it is not
                        foreach (var operand in to.Item1.Operands)
                            if (operand.Kind == SlpKind.Splat && operand.Lanes.Contains(value)) return false;
                        continue;
                    }
                    if (user is PhiValue) continue;
                    if (user.BasicBlock == pack.Last!.BasicBlock && position.TryGetValue(user, out int u) && u < at) return false;
                }
            }
            foreach (var (value, lane) in trial) lanes[value] = lane;
            WasmBackend.WithinThreadSimdPackCount += trial.Values.Select(t => t.Item1).Distinct().Count();
            return true;
        }

        /// <summary>The pack of these four values, or null. New packs go to <paramref name="trial"/>.</summary>
        private SlpPack? SlpGrow(Value[] v, Dictionary<Value, int> position, Dictionary<Value, (SlpPack, int)> lanes, Dictionary<Value, (SlpPack, int)> trial, int depth)
        {
            if (depth > 24) return null;
            for (int k = 0; k < 4; k++)
                if (v[k].BasicValueType != BasicValueType.Float32) return null;
            bool same = v[1] == v[0] && v[2] == v[0] && v[3] == v[0];
            bool sameConstant = v.All(x => x is PrimitiveValue p && p.RawValue == ((PrimitiveValue)v[0]).RawValue && v[0] is PrimitiveValue);
            if (same || sameConstant)
            {
                // a packed value used by all four lanes would have to be read out of its own pack: not worth its ordering rules
                if (same && (trial.ContainsKey(v[0]) || lanes.ContainsKey(v[0]))) return null;
                return new SlpPack { Kind = SlpKind.Splat, Lanes = v };
            }
            // already packed: only as exactly this pack, in this order
            if (trial.TryGetValue(v[0], out var known))
            {
                for (int k = 0; k < 4; k++)
                    if (!trial.TryGetValue(v[k], out var at) || at.Item1 != known.Item1 || at.Item2 != k) return null;
                return known.Item1;
            }
            for (int k = 0; k < 4; k++)
            {
                if (trial.ContainsKey(v[k]) || lanes.ContainsKey(v[k]) || v[k].BasicBlock != v[0].BasicBlock) return null;
                for (int j = 0; j < k; j++) if (v[j] == v[k]) return null;
            }
            SlpPack? pack = null;
            if (v.All(x => x is Load))
            {
                if (!SlpElement((Load)v[0], out var view, out var index, out long offset)) return null;
                for (int k = 1; k < 4; k++)
                    if (!SlpElement((Load)v[k], out var vk, out var ik, out long ok) || vk != view || ik != index || ok != offset + k) return null;
                SlpNumber(v[0].BasicBlock, position);
                int from = v.Min(x => position[x]), to = v.Max(x => position[x]);
                if (!SlpOnlyReads(v[0].BasicBlock, from, to)) return null;
                pack = new SlpPack { Kind = SlpKind.Load };
            }
            else if (v.All(x => x is BinaryArithmeticValue b && SlpOpcode(b) != 0 && b.Kind == ((BinaryArithmeticValue)v[0]).Kind && v[0] is BinaryArithmeticValue))
            {
                var left = SlpGrow(v.Select(x => ((BinaryArithmeticValue)x).Left.Resolve()).ToArray(), position, lanes, trial, depth + 1);
                var right = left == null ? null : SlpGrow(v.Select(x => ((BinaryArithmeticValue)x).Right.Resolve()).ToArray(), position, lanes, trial, depth + 1);
                if (right == null) return null;
                pack = new SlpPack { Kind = SlpKind.Operation, Operands = new[] { left!, right } };
            }
            else if (v.All(x => x is TernaryArithmeticValue t && SlpMultiplyAdd(t)))
            {
                var ops = new SlpPack[3];
                for (int o = 0; o < 3; o++)
                {
                    var p = SlpGrow(v.Select(x => x[o].Resolve()).ToArray(), position, lanes, trial, depth + 1);
                    if (p == null) return null;
                    ops[o] = p;
                }
                pack = new SlpPack { Kind = SlpKind.Operation, Operands = ops };
            }
            if (pack == null) return null;
            SlpNumber(v[0].BasicBlock, position);
            pack.Lanes = v;
            pack.Last = v.OrderByDescending(x => position[x]).First();
            for (int k = 0; k < 4; k++) trial[v[k]] = (pack, k);
            return pack;
        }

        private static void SlpNumber(BasicBlock block, Dictionary<Value, int> position)
        {
            int n = 0;
            foreach (var entry in block)
            {
                if (n == 0 && position.ContainsKey(entry.Value)) return;
                position[entry.Value] = n++;
            }
        }

        /// <summary>Between two places of a block: nothing that can write memory or call.</summary>
        private static bool SlpOnlyReads(BasicBlock block, int from, int to)
        {
            int n = 0;
            foreach (var entry in block)
            {
                if (n > from && n < to && entry.Value is SideEffectValue and not Load) return false;
                if (n > from && n < to && entry.Value is MethodCall) return false;
                n++;
            }
            return true;
        }

        // ---------------------------------------------------------------- emission

        /// <summary>
        /// Emits <paramref name="value"/>'s pack (at the pack's last member) or nothing (the other members); false for a value in no pack,
        /// whose packed operands are then in their scalar locals.
        /// </summary>
        private bool TryEmitSlp(Value value)
        {
            if (_slpLanes == null) return false;
            if (!_slpLanes.TryGetValue(value, out var at))
            {
                // not a phi's: those are read on the edges (PushPhiValues), and a back edge value does not exist yet at the top of the block
                if (value is not PhiValue)
                    foreach (var node in value.Nodes) SlpUse(node.Resolve());
                return false;
            }
            var pack = at.Pack;
            if (pack.Kind == SlpKind.Phi || pack.Last != value) return true;
            if (pack.Kind == SlpKind.Load)
            {
                EmitGetLocal(((Load)pack.Lanes[0]).Source.Resolve());
                WasmModuleBuilder.EmitSimdMem(Code, WasmOpCodes.V128Load, 2, 0);
            }
            else
            {
                PushSlp(pack.Operands[0]);
                PushSlp(pack.Operands[1]);
                if (value is BinaryArithmeticValue binary)
                    WasmModuleBuilder.EmitSimd(Code, SlpOpcode(binary));
                else
                {
                    // a * b + c, two roundings, as GenerateCode(TernaryArithmeticValue)
                    WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F32x4Mul);
                    PushSlp(pack.Operands[2]);
                    WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F32x4Add);
                }
            }
            WasmModuleBuilder.EmitLocalSet(Code, SlpLocal(pack));
            return true;
        }

        private uint SlpLocal(SlpPack pack) => pack.Local ??= AllocateNewLocal(WasmOpCodes.V128);

        /// <summary>Pushes an operand pack as a v128.</summary>
        private void PushSlp(SlpPack pack)
        {
            if (pack.Kind != SlpKind.Splat)
                WasmModuleBuilder.EmitLocalGet(Code, SlpLocal(pack));
            else if (pack.Lanes[0] is PrimitiveValue constant)
                WasmModuleBuilder.EmitF32x4ConstSplat(Code, constant.Float32Value);
            else
            {
                SlpUse(pack.Lanes[0]); // a phi that a later group packed
                EmitGetLocal(pack.Lanes[0]);
                WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F32x4Splat);
            }
        }

        /// <summary>Before a scalar use: puts the lane of a packed value into its scalar local, once per stretch of code.</summary>
        private void SlpUse(Value value)
        {
            if (_slpLanes == null || !_slpLanes.TryGetValue(value, out var at) || !_slpExtracted.Add(value)) return;
            WasmModuleBuilder.EmitLocalGet(Code, SlpLocal(at.Pack));
            WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F32x4ExtractLane, (byte)at.Lane);
            WasmModuleBuilder.EmitLocalSet(Code, GetLocal(value));
        }

        /// <summary>
        /// The copy of a packed phi on the edge from <paramref name="source"/>: pushes the v128 for the pack's first lane and adds its local to
        /// <paramref name="setOrder"/>; nothing for the other lanes. False for a phi in no pack.
        /// </summary>
        private bool TryPushSlpPhi(PhiValue phi, BasicBlock source, List<uint> setOrder)
        {
            if (_slpLanes == null || !_slpLanes.TryGetValue(phi, out var at)) return false;
            if (at.Lane != 0) return true;
            var pack = at.Pack;
            if (source == pack.BackEdge)
                PushSlp(pack.Next!);
            else
            {
                var entry = new Value[4];
                for (int k = 0; k < 4; k++)
                {
                    var lane = (PhiValue)pack.Lanes[k];
                    entry[k] = lane[lane.Sources[0] == source ? 0 : 1].Resolve();
                }
                if (entry.All(x => x is PrimitiveValue p && entry[0] is PrimitiveValue q && p.RawValue == q.RawValue))
                    WasmModuleBuilder.EmitF32x4ConstSplat(Code, ((PrimitiveValue)entry[0]).Float32Value);
                else
                {
                    foreach (var x in entry) SlpUse(x);
                    EmitGetLocal(entry[0]);
                    WasmModuleBuilder.EmitSimd(Code, WasmOpCodes.F32x4Splat);
                    for (int k = 1; k < 4; k++)
                    {
                        EmitGetLocal(entry[k]);
                        WasmModuleBuilder.EmitSimdLane(Code, WasmOpCodes.F32x4ReplaceLane, (byte)k);
                    }
                }
            }
            setOrder.Add(SlpLocal(pack));
            return true;
        }
    }
}
