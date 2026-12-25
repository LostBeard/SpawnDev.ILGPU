// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: AcceleratorSpecializer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Rewriting;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Runtime;
using System.Collections.Generic;

namespace ILGPU.IR.Transformations
{
    /// <summary>
    /// Represents a device specializer that instantiates device-specific constants
    /// and updates device-specific functionality.
    /// </summary>
    /// <remarks>
    /// Note that this class does not perform recursive specialization operations.
    /// </remarks>
    public class AcceleratorSpecializer : SequentialUnorderedTransformation
    {
        #region Nested Types

        private readonly struct SpecializerData
        {
            /// <summary>
            /// Constructs a new data instance.
            /// </summary>
            public SpecializerData(
                AcceleratorSpecializer specializer,
                IRContext context,
                List<Value> toImplement,
                List<Value> toFold)
            {
                ToImplement = toImplement;
                ToFold = toFold;
                Specializer = specializer;
                Context = context;
            }

            /// <summary>
            /// A list of values to be implemented in the next step.
            /// </summary>
            public List<Value> ToImplement { get; }

            /// <summary>
            /// The users of a specialized accelerator type, folded to constants in the
            /// next step (see <see cref="FoldConstantUsers"/>).
            /// </summary>
            public List<Value> ToFold { get; }

            /// <summary>
            /// Returns the parent specializer instance.
            /// </summary>
            public AcceleratorSpecializer Specializer { get; }

            /// <summary>
            /// Returns the current IR context.
            /// </summary>
            public IRContext Context { get; }

            /// <summary>
            /// Returns the current accelerator type.
            /// </summary>
            public readonly AcceleratorType AcceleratorType =>
                Specializer.AcceleratorType;

            /// <summary>
            /// Returns the current warp size (if any).
            /// </summary>
            public readonly int? WarpSize => Specializer.WarpSize;

            /// <summary>
            /// Returns the target-platform specific integer pointer type.
            /// </summary>
            public readonly PrimitiveType IntPointerType => Specializer.IntPointerType;

            /// <summary>
            /// Returns true if assertions are enabled.
            /// </summary>
            public readonly bool EnableAssertions => Specializer.EnableAssertions;

            /// <summary>
            /// Returns true if IO is enabled.
            /// </summary>
            public readonly bool EnableIOOperations => Specializer.EnableIOOperations;
        }

        #endregion

        #region Rewriter Methods

        /// <summary>
        /// Specializes accelerator-specific values.
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            Value value,
            int constant)
        {
            var newValue = context.Builder.CreatePrimitiveValue(
                value.Location,
                constant);
            context.ReplaceAndRemove(value, newValue);
        }

        /// <summary>
        /// Specializes accelerator-type values.
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            SpecializerData data,
            AcceleratorTypeValue value)
        {
            // `Accelerator.CurrentType == AcceleratorType.Cuda` (CudaAsm.IsSupported) is a
            // compare built before this pass, so replacing its operand leaves
            // compare(const, const), which no later pass folds: the branch it guards
            // stayed in the code (with an inline PTX block a non-PTX backend cannot
            // compile). Its users are folded after the rewrite.
            foreach (Value use in value.Uses)
                data.ToFold.Add(use);
            Specialize(context, value, (int)data.AcceleratorType);
        }

        /// <summary>
        /// Specializes warp size values.
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            SpecializerData data,
            WarpSizeValue value)
        {
            var warpSizeValue = data.WarpSize;
            if (!warpSizeValue.HasValue)
                return;
            Specialize(context, value, warpSizeValue.Value);
        }

        /// <summary>
        /// Returns true if we have to adjust the source cast operation.
        /// </summary>
        private static bool CanSpecialize(
            SpecializerData data,
            IntAsPointerCast value) =>
            data.Specializer.SpecializePointerCasts &&
            value.SourceType != data.IntPointerType;

        /// <summary>
        /// Specializes int to native pointer casts.
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            SpecializerData data,
            IntAsPointerCast value)
        {
            // Convert from int -> native int type -> pointer
            var builder = context.Builder;

            // int -> native int type
            var convertToNativeInt = builder.CreateConvert(
                value.Location,
                value.Value,
                data.IntPointerType);

            // native int type -> pointer
            var convert = builder.CreateIntAsPointerCast(
                value.Location,
                convertToNativeInt);

            context.ReplaceAndRemove(value, convert);
        }

        /// <summary>
        /// Returns true if we have to adjust the source cast operation.
        /// </summary>
        private static bool CanSpecialize(
            SpecializerData data,
            PointerAsIntCast value) =>
            data.Specializer.SpecializePointerCasts &&
            value.TargetType != data.IntPointerType;

        /// <summary>
        /// Specializes native pointer to int casts.
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            SpecializerData data,
            PointerAsIntCast value)
        {
            // Convert from ptr -> native int type -> desired int type
            var builder = context.Builder;

            // ptr -> native int type
            var convertToNativeType = builder.CreatePointerAsIntCast(
                value.Location,
                value.Value,
                data.IntPointerType.BasicValueType);

            // native int type -> desired int type
            var convert = builder.CreateConvert(
                value.Location,
                convertToNativeType,
                value.TargetType);

            context.ReplaceAndRemove(value, convert);
        }

        /// <summary>
        /// Removes or collects debug operations.
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            SpecializerData data,
            DebugAssertOperation value)
        {
            if (data.EnableAssertions)
                data.ToImplement.Add(value);
            else
                context.Remove(value);
        }

        /// <summary>
        /// Removes or collects IO operations.
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            SpecializerData data,
            WriteToOutput value)
        {
            if (data.EnableIOOperations)
                data.ToImplement.Add(value);
            else
                context.Remove(value);
        }

        /// <summary>
        /// Collects alignment operations (for debugging purposes).
        /// </summary>
        private static void Specialize(
            RewriterContext context,
            SpecializerData data,
            AsAligned value) =>
            data.ToImplement.Add(value);

        #endregion

        #region Rewriter

        /// <summary>
        /// The internal rewriter.
        /// </summary>
        private static readonly Rewriter<SpecializerData> Rewriter =
            new Rewriter<SpecializerData>();

        /// <summary>
        /// Registers all rewriting patterns.
        /// </summary>
        static AcceleratorSpecializer()
        {
            Rewriter.Add<AcceleratorTypeValue>(Specialize);
            Rewriter.Add<WarpSizeValue>(Specialize);

            Rewriter.Add<DebugAssertOperation>(Specialize);
            Rewriter.Add<WriteToOutput>(Specialize);

            Rewriter.Add<AsAligned>(
                (data, _) => data.Specializer.EnableAssertions,
                Specialize);

            Rewriter.Add<IntAsPointerCast>(CanSpecialize, Specialize);
            Rewriter.Add<PointerAsIntCast>(CanSpecialize, Specialize);
        }

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new device specializer.
        /// </summary>
        /// <param name="acceleratorType">The accelerator type.</param>
        /// <param name="warpSize">The warp size (if any).</param>
        /// <param name="intPointerType">The native integer pointer type.</param>
        /// <param name="enableAssertions">True, if the assertions are enabled.</param>
        /// <param name="enableIOOperations">True, if the IO is enabled.</param>
        public AcceleratorSpecializer(
            AcceleratorType acceleratorType,
            int? warpSize,
            PrimitiveType intPointerType,
            bool enableAssertions,
            bool enableIOOperations)
            : this(
                  acceleratorType,
                  warpSize,
                  intPointerType,
                  enableAssertions,
                  enableIOOperations,
                  specializePointerCasts: true,
                  removeFoldedBranches: false)
        { }

        /// <summary>
        /// Constructs a new device specializer.
        /// </summary>
        /// <param name="acceleratorType">The accelerator type.</param>
        /// <param name="warpSize">
        /// The warp size, or null to leave <see cref="WarpSizeValue"/> to the code
        /// generator.
        /// </param>
        /// <param name="intPointerType">The native integer pointer type.</param>
        /// <param name="enableAssertions">True, if the assertions are enabled.</param>
        /// <param name="enableIOOperations">True, if the IO is enabled.</param>
        /// <param name="specializePointerCasts">
        /// True, if int/pointer casts are routed through
        /// <paramref name="intPointerType"/>; false leaves them to the code generator
        /// (a backend whose generator implements every cast width itself).
        /// </param>
        /// <param name="removeFoldedBranches">
        /// True, if a method in which an accelerator type was folded gets its branches
        /// on constant conditions removed right here (an
        /// <see cref="UnreachableCodeElimination"/> of that method only), for a pipeline
        /// with no such pass after this one.
        /// </param>
        public AcceleratorSpecializer(
            AcceleratorType acceleratorType,
            int? warpSize,
            PrimitiveType intPointerType,
            bool enableAssertions,
            bool enableIOOperations,
            bool specializePointerCasts,
            bool removeFoldedBranches)
        {
            AcceleratorType = acceleratorType;
            WarpSize = warpSize;
            IntPointerType = intPointerType;
            EnableAssertions = enableAssertions;
            EnableIOOperations = enableIOOperations;
            SpecializePointerCasts = specializePointerCasts;
            RemoveFoldedBranches = removeFoldedBranches;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the current accelerator type.
        /// </summary>
        public AcceleratorType AcceleratorType { get; }

        /// <summary>
        /// Returns the current warp size (if any).
        /// </summary>
        public int? WarpSize { get; }

        /// <summary>
        /// Returns the target-platform specific integer pointer type.
        /// </summary>
        public PrimitiveType IntPointerType { get; }

        /// <summary>
        /// Returns true if assertions are enabled.
        /// </summary>
        public bool EnableAssertions { get; }

        /// <summary>
        /// Returns true if debug output is enabled.
        /// </summary>
        public bool EnableIOOperations { get; }

        /// <summary>
        /// Returns true if int/pointer casts are routed through
        /// <see cref="IntPointerType"/>.
        /// </summary>
        public bool SpecializePointerCasts { get; }

        /// <summary>
        /// Returns true if the branches a folded accelerator type made constant are
        /// removed by this pass (see the constructor).
        /// </summary>
        public bool RemoveFoldedBranches { get; }

        #endregion

        #region Methods

        /// <summary>
        /// Applies an accelerator-specialization transformation.
        /// </summary>
        protected override bool PerformTransformation(
            IRContext context,
            Method.Builder builder)
        {
            var toImplement = new List<Value>(16);
            var toFold = new List<Value>();
            var data = new SpecializerData(this, context, toImplement, toFold);
            if (!Rewriter.Rewrite(builder.SourceBlocks, builder, data))
                return false;

            bool foldedAcceleratorType = toFold.Count > 0;
            FoldConstantUsers(builder, toFold);

            foreach (var value in toImplement)
            {
                switch (value)
                {
                    case DebugAssertOperation assert:
                        Implement(context, builder, builder[assert.BasicBlock], assert);
                        break;
                    case WriteToOutput write:
                        Implement(context, builder, builder[write.BasicBlock], write);
                        break;
                    case AsAligned aligned:
                        Implement(context, builder, builder[aligned.BasicBlock], aligned);
                        break;
                    default:
                        throw builder.GetInvalidOperationException();
                }
            }

            // Only methods that read Accelerator.CurrentType: every other method keeps
            // its code exactly as it was
            if (RemoveFoldedBranches && foldedAcceleratorType)
                new UnreachableCodeElimination().Apply(builder);
            return true;
        }

        /// <summary>
        /// Folds the given compares and arithmetic operations whose operands are all
        /// constants now, and then their users in turn, so a branch on
        /// <c>Accelerator.CurrentType</c> (<c>if (CudaAsm.IsSupported)</c>, also negated
        /// or combined) gets a constant condition that
        /// <see cref="UnreachableCodeElimination"/> removes. The IR builder folds such
        /// operations when it creates them; this rebuilds them once their operand became
        /// a constant.
        /// </summary>
        private static void FoldConstantUsers(
            Method.Builder builder,
            List<Value> worklist)
        {
            while (worklist.Count > 0)
            {
                var value = worklist[worklist.Count - 1];
                worklist.RemoveAt(worklist.Count - 1);
                // A branch on a constant is not folded here, and has no place in its block
                if (value.IsReplaced || value is TerminatorValue)
                    continue;

                var blockBuilder = builder[value.BasicBlock];
                blockBuilder.SetupInsertPosition(value);
                Value? folded = value switch
                {
                    CompareValue compare when
                        compare.Left.Resolve() is PrimitiveValue &&
                        compare.Right.Resolve() is PrimitiveValue =>
                        (Value)blockBuilder.CreateCompare(
                            compare.Location,
                            compare.Left,
                            compare.Right,
                            compare.Kind,
                            compare.Flags),
                    UnaryArithmeticValue unary when
                        unary.Value.Resolve() is PrimitiveValue =>
                        (Value)blockBuilder.CreateArithmetic(
                            unary.Location,
                            unary.Value,
                            unary.Kind,
                            unary.Flags),
                    BinaryArithmeticValue binary when
                        binary.Left.Resolve() is PrimitiveValue &&
                        binary.Right.Resolve() is PrimitiveValue =>
                        (Value)blockBuilder.CreateArithmetic(
                            binary.Location,
                            binary.Left,
                            binary.Right,
                            binary.Kind,
                            binary.Flags),
                    _ => (Value?)null,
                };
                if (folded is null)
                    continue;
                if (folded is not PrimitiveValue)
                {
                    // Not folded by the builder: keep the original operation
                    blockBuilder.Remove(folded);
                    continue;
                }

                foreach (Value use in value.Uses)
                    worklist.Add(use);
                value.Replace(folded);
                blockBuilder.Remove(value);
            }
        }

        /// <summary>
        /// Specializes debug output operations (if any). Note that this default
        /// implementation removes the output operations from the current program.
        /// </summary>
        /// <param name="context">The parent IR context.</param>
        /// <param name="methodBuilder">The parent method builder.</param>
        /// <param name="builder">The current block builder.</param>
        /// <param name="debugAssert">The debug assert operation.</param>
        protected virtual void Implement(
            IRContext context,
            Method.Builder methodBuilder,
            BasicBlock.Builder builder,
            DebugAssertOperation debugAssert) =>
            builder.Remove(debugAssert);

        /// <summary>
        /// Specializes IO output operations (if any). Note that this default
        /// implementation removes the output operations from the current program.
        /// </summary>
        /// <param name="context">The parent IR context.</param>
        /// <param name="methodBuilder">The parent method builder.</param>
        /// <param name="builder">The current block builder.</param>
        /// <param name="writeToOutput">The IO output operation.</param>
        protected virtual void Implement(
            IRContext context,
            Method.Builder methodBuilder,
            BasicBlock.Builder builder,
            WriteToOutput writeToOutput) =>
            builder.Remove(writeToOutput);

        /// <summary>
        /// Specializes as-aligned operations (if any) for debugging purposes (if
        /// enabled). Note that this default implementation does not perform any
        /// operation.
        /// </summary>
        /// <param name="context">The parent IR context.</param>
        /// <param name="methodBuilder">The parent method builder.</param>
        /// <param name="builder">The current block builder.</param>
        /// <param name="asAligned">The current alignment operation.</param>
        protected virtual void Implement(
            IRContext context,
            Method.Builder methodBuilder,
            BasicBlock.Builder builder,
            AsAligned asAligned)
        { }

        #endregion
    }
}

