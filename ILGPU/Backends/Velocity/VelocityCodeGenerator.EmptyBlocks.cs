// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: VelocityCodeGenerator.EmptyBlocks.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.IL;
using ILGPU.IR;
using ILGPU.IR.Values;
using System.Reflection.Emit;

namespace ILGPU.Backends.Velocity
{
    // The code falls through from block to block, also through those no lane has come to: the arm of an `if` nobody takes was
    // computed in full and thrown away, reads and writes excepted. A block with enough work asks for its lanes first and is
    // jumped over without any.
    partial class VelocityCodeGenerator<TILEmitter>
    {
        #region Blocks Without Lanes

        /// <summary>
        /// The work, in simple operations, from which on a block is worth a test and a jump.
        /// </summary>
        private const int MinWorkToSkip = 8;

        /// <summary>
        /// Emits the jump over a block no lane has come to, if the block may be left out and is worth it. Its code runs only
        /// with lanes then.
        /// </summary>
        /// <param name="block">The block whose code follows.</param>
        /// <param name="behind">The label to be marked behind the block.</param>
        private bool TryEmitJumpWithoutLanes(BasicBlock block, out ILLabel behind)
        {
            behind = default;
            if (activeBlocks.IsActive(block) || !CanBeLeftOut(block) || GetWork(block) < MinWorkToSkip)
                return false;

            behind = Emitter.DeclareLabel();
            Emitter.Emit(LocalOperation.Load, GetBlockMask(block));
            Specializer.CheckForAnyActiveLaneMask(Emitter);
            Emitter.Emit(OpCodes.Brfalse, behind);
            activeBlocks.Enter(block);
            return true;
        }

        /// <summary>
        /// Returns true if the block does nothing at all without lanes. That is not so for the edges into, out of and back in
        /// a loop, which jump and change the loop's masks, and for what a warp without lanes has to take part in.
        /// </summary>
        private bool CanBeLeftOut(BasicBlock block)
        {
            if (block == Method.EntryBlock || masks.IsHeader(block, out _) ||
                masks.IsBackEdgeBlock(block) || block.Terminator is ReturnTerminator)
            {
                return false;
            }
            foreach (var successor in block.Successors)
            {
                if (masks.IsHeader(successor, out _) || masks.IsExit(successor, out _))
                    return false;
            }
            foreach (var entry in block)
            {
                if (entry.Value is BarrierOperation or MemoryBarrier or IR.Values.Broadcast or
                    ShuffleOperation or MethodCall or LanguageEmitValue)
                {
                    return false;
                }
            }
            return true;
        }

        private static int GetWork(BasicBlock block)
        {
            int work = 0;
            foreach (var entry in block)
            {
                work += entry.Value.Resolve() switch
                {
                    PhiValue or PrimitiveValue or UndefinedValue => 0,
                    // Each has a test of its own in a block that can run without lanes
                    IR.Values.Load or IR.Values.Store or AtomicValue => 4,
                    UnaryArithmeticValue unary => IsFunction(unary.Kind) ? 20 : 1,
                    BinaryArithmeticValue binary => binary.Kind switch
                    {
                        BinaryArithmeticKind.PowF or BinaryArithmeticKind.Atan2F or
                        BinaryArithmeticKind.BinaryLogF => 20,
                        BinaryArithmeticKind.Div or BinaryArithmeticKind.Rem => 6,
                        _ => 1,
                    },
                    _ => 1,
                };
            }
            return work;
        }

        private static bool IsFunction(UnaryArithmeticKind kind) => kind is
            UnaryArithmeticKind.ExpF or UnaryArithmeticKind.Exp2F or
            UnaryArithmeticKind.LogF or UnaryArithmeticKind.Log2F or UnaryArithmeticKind.Log10F or
            UnaryArithmeticKind.SinF or UnaryArithmeticKind.CosF or UnaryArithmeticKind.TanF or
            UnaryArithmeticKind.SinhF or UnaryArithmeticKind.CoshF or UnaryArithmeticKind.TanhF or
            UnaryArithmeticKind.AsinF or UnaryArithmeticKind.AcosF or UnaryArithmeticKind.AtanF;

        #endregion
    }
}
