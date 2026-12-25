// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2018-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: ControlFlow.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Util;
using System;

namespace ILGPU.Frontend
{
    partial class CodeGenerator
    {
        /// <summary>
        /// Realizes a return instruction.
        /// </summary>
        private void MakeReturn()
        {
            var returnType = MethodBuilder.Method.ReturnType;

            if (returnType.IsVoidType)
            {
                Builder.CreateReturn(Location);
            }
            else
            {
                // An unsigned return type narrows to an unsigned result, as arguments
                // of unsigned parameter types do (PopMethodArgs)
                Builder.CreateReturn(
                    Location,
                    Block.Pop(
                        returnType,
                        Method.GetReturnType().IsUnsignedInt()
                            ? ConvertFlags.TargetUnsigned
                            : ConvertFlags.None));
            }
        }

        /// <summary>
        /// Realizes a throw instruction.
        /// </summary>
        /// <param name="instruction">The throw instruction.</param>
        /// <remarks>
        /// No exception can leave a kernel. The method ends here, and its result is the
        /// default value of its type. With assertions the throw is one that fails.
        /// </remarks>
        private void MakeThrow(ILInstruction instruction)
        {
            MakeFailedAssertion(
                (instruction.Argument as Type)?.Name ?? nameof(Exception));
            var returnType = MethodBuilder.Method.ReturnType;
            if (returnType.IsVoidType)
                Builder.CreateReturn(Location);
            else
                Builder.CreateReturn(Location, Builder.CreateNull(Location, returnType));
        }

        /// <summary>
        /// Creates an assertion that fails where .NET would throw an exception.
        /// </summary>
        /// <param name="what">What is thrown.</param>
        private void MakeFailedAssertion(string what)
        {
            MethodBuilder.Method.AddFlags(MethodFlags.MayThrow);
            if (!Context.Properties.EnableAssertions)
                return;
            Builder.CreateDebugAssert(
                Location,
                Builder.CreatePrimitiveValue(Location, false),
                Builder.CreatePrimitiveValue(
                    Location,
                    string.Format(ErrorMessages.ThrowInKernel, what, Method.Name)));
        }

        /// <summary>
        /// Realizes an unconditional branch instruction.
        /// </summary>
        private void MakeBranch()
        {
            var targets = Block.GetBuilderTerminator(1);
            Builder.CreateBranch(Location, targets[0]);
        }

        /// <summary>
        /// Realizes a conditional branch instruction.
        /// </summary>
        /// <param name="compareKind">The comparison type of the condition.</param>
        /// <param name="instructionFlags">The instruction flags.</param>
        private void MakeBranch(
            CompareKind compareKind,
            ILInstructionFlags instructionFlags)
        {
            var targets = Block.GetBuilderTerminator(2);

            var condition = CreateCompare(compareKind, instructionFlags);
            Builder.CreateIfBranch(
                Location,
                condition,
                targets[0],
                targets[1]);
        }

        /// <summary>
        /// Make an intrinsic branch.
        /// </summary>
        /// <param name="kind">The current compare kind.</param>
        private void MakeIntrinsicBranch(CompareKind kind)
        {
            var targets = Block.GetBuilderTerminator(2);

            var comparisonValue = BoxAsCondition(
                Block.PopCompareValue(Location, ConvertFlags.None));
            var rightValue = Builder.CreatePrimitiveValue(
                Location,
                comparisonValue.BasicValueType,
                0);

            var condition = CreateCompare(
                comparisonValue,
                rightValue,
                kind,
                CompareFlags.None);
            Builder.CreateIfBranch(
                Location,
                condition,
                targets[0],
                targets[1]);
        }

        /// <summary>
        /// Make a true branch.
        /// </summary>
        private void MakeBranchTrue() => MakeIntrinsicBranch(CompareKind.NotEqual);

        /// <summary>
        /// Make a false branch.
        /// </summary>
        private void MakeBranchFalse() => MakeIntrinsicBranch(CompareKind.Equal);

        /// <summary>
        /// Realizes a switch instruction.
        /// </summary>
        /// <param name="branchTargets">All switch branch targets.</param>
        private void MakeSwitch(ILInstructionBranchTargets branchTargets)
        {
            var targets = Block.GetBuilderTerminator(branchTargets.Count);

            var switchValue = Block.PopInt(Location, ConvertFlags.TargetUnsigned);
            var targetList = targets.ToInlineList();
            Builder.CreateSwitchBranch(
                Location,
                switchValue,
                ref targetList);
        }
    }
}
