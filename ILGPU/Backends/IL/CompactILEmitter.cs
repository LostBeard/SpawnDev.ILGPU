// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CompactILEmitter.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics;

namespace ILGPU.Backends.IL
{
    /// <summary>
    /// An IL emitter for large methods. It keeps the instructions until <see cref="Finish"/> and
    /// writes less than it was given.
    /// </summary>
    /// <remarks>
    /// .NET's JIT compiles a method of more than 60,000 bytes of IL without any optimization
    /// (MinOpts), for good and without a word, and a Velocity kernel is one method: ML's Q8_0
    /// kernel had 62,420 bytes and called every vector operation (2026-12-28).
    /// <list type="bullet">
    /// <item>The locals that are used most get the first numbers. An access takes one byte for the
    /// first four, two up to number 255 and four from there on.</item>
    /// <item>A vector local gets the type that most of its accesses want. Velocity keeps every
    /// value of 32 bit lanes as a vector of integers, so each operation on floats came with a
    /// call that changes nothing but the type of its operands, and one for its result.</item>
    /// <item>A value that is stored and loaded again at once, and never after that, stays on
    /// the stack.</item>
    /// <item>A local that nothing uses is not declared.</item>
    /// </list>
    /// </remarks>
    public readonly struct CompactILEmitter : IILEmitter
    {
        #region Nested Types

        private enum Kind
        {
            Plain,
            Mark,
            Local,
            Argument,
            Call,
            NewObject,
            Alloca,
            String,
            Int32,
            Int64,
            Float32,
            Float64,
            Branch,
            Type,
            Field,
            Switch,
            WriteLine,
            Removed
        }

        private readonly record struct Instruction(
            Kind Kind,
            OpCode OpCode = default,
            int Index = 0,
            long Integer = 0,
            double Float = 0,
            object? Operand = null);

        private sealed class Body
        {
            public readonly List<Instruction> Instructions = new();
            public readonly List<Type> Locals = new();
            public int NumLabels;
            public string? JitLimit;
        }

        #endregion

        #region Instance

        private readonly ILEmitter target;
        private readonly Body body;

        /// <summary>
        /// Constructs a new compact IL emitter.
        /// </summary>
        /// <param name="generator">The associated IL generator.</param>
        public CompactILEmitter(ILGenerator generator)
        {
            target = new ILEmitter(generator);
            body = new Body();
        }

        #endregion

        #region Properties

        /// <summary>
        /// The limit of .NET's JIT that the finished method exceeds, in words; null when the JIT
        /// optimizes it. (DEFAULT_MIN_OPTS_* in compiler.h of .NET 10.)
        /// </summary>
        public string? JitLimit => body.JitLimit;

        #endregion

        #region Methods

        private void Add(in Instruction instruction) =>
            body.Instructions.Add(instruction);

        /// <summary cref="IILEmitter.DeclareLocal(Type)"/>
        public ILLocal DeclareLocal(Type type)
        {
            body.Locals.Add(type);
            return new ILLocal(body.Locals.Count - 1, type);
        }

        /// <summary cref="IILEmitter.DeclarePinnedLocal(Type)"/>
        public ILLocal DeclarePinnedLocal(Type type) => DeclareLocal(type);

        /// <summary cref="IILEmitter.DeclareLabel"/>
        public ILLabel DeclareLabel() => new(body.NumLabels++);

        /// <summary cref="IILEmitter.MarkLabel(ILLabel)"/>
        public void MarkLabel(ILLabel label) =>
            Add(new(Kind.Mark, Index: label.Index));

        /// <summary cref="IILEmitter.Emit(LocalOperation, ILLocal)"/>
        public void Emit(LocalOperation operation, ILLocal local) =>
            Add(new(Kind.Local, Index: local.Index, Integer: (long)operation));

        /// <summary cref="IILEmitter.Emit(ArgumentOperation, int)"/>
        public void Emit(ArgumentOperation operation, int argumentIndex) =>
            Add(new(Kind.Argument, Index: argumentIndex, Integer: (long)operation));

        /// <summary cref="IILEmitter.EmitCall(MethodInfo)"/>
        public void EmitCall(MethodInfo target) =>
            Add(new(Kind.Call, Operand: target));

        /// <summary cref="IILEmitter.EmitNewObject(ConstructorInfo)"/>
        public void EmitNewObject(ConstructorInfo info) =>
            Add(new(Kind.NewObject, Operand: info));

        /// <summary cref="IILEmitter.EmitAlloca(int)"/>
        public void EmitAlloca(int size) =>
            Add(new(Kind.Alloca, Index: size));

        /// <summary cref="IILEmitter.EmitConstant(string)"/>
        public void EmitConstant(string constant) =>
            Add(new(Kind.String, Operand: constant));

        /// <summary cref="IILEmitter.EmitConstant(int)"/>
        public void EmitConstant(int constant) =>
            Add(new(Kind.Int32, Index: constant));

        /// <summary cref="IILEmitter.EmitConstant(long)"/>
        public void EmitConstant(long constant) =>
            Add(new(Kind.Int64, Integer: constant));

        /// <summary cref="IILEmitter.EmitConstant(float)"/>
        public void EmitConstant(float constant) =>
            // The bits: a signaling NaN does not survive the way through a double
            Add(new(Kind.Float32, Index: unchecked((int)Interop.FloatAsInt(constant))));

        /// <summary cref="IILEmitter.EmitConstant(double)"/>
        public void EmitConstant(double constant) =>
            Add(new(Kind.Float64, Float: constant));

        /// <summary cref="IILEmitter.Emit(OpCode)"/>
        public void Emit(OpCode opCode) =>
            Add(new(Kind.Plain, opCode));

        /// <summary cref="IILEmitter.Emit(OpCode, ILLabel)"/>
        public void Emit(OpCode opCode, ILLabel label) =>
            Add(new(Kind.Branch, opCode, label.Index));

        /// <summary cref="IILEmitter.Emit(OpCode, Type)"/>
        public void Emit(OpCode opCode, Type type) =>
            Add(new(Kind.Type, opCode, Operand: type));

        /// <summary cref="IILEmitter.Emit(OpCode, FieldInfo)"/>
        public void Emit(OpCode opCode, FieldInfo field) =>
            Add(new(Kind.Field, opCode, Operand: field));

        /// <summary cref="IILEmitter.EmitSwitch(ILLabel[])"/>
        public void EmitSwitch(params ILLabel[] labels) =>
            Add(new(Kind.Switch, Operand: labels));

        /// <summary cref="IILEmitter.EmitWriteLine"/>
        public void EmitWriteLine(string message) =>
            Add(new(Kind.WriteLine, Operand: message));

        /// <summary>
        /// Returns true for a call like <see cref="Vector256.AsSingle{T}"/>, which changes the
        /// type of a vector and none of its bits.
        /// </summary>
        private static bool IsRetyping(
            in Instruction instruction,
            out (Type From, Type To) types)
        {
            types = default;
            if (instruction.Kind != Kind.Call ||
                instruction.Operand is not MethodInfo { IsStatic: true } method ||
                !method.Name.StartsWith("As", StringComparison.Ordinal) ||
                method.DeclaringType != typeof(Vector128) &&
                method.DeclaringType != typeof(Vector256) &&
                method.DeclaringType != typeof(Vector512))
            {
                return false;
            }
            var parameters = method.GetParameters();
            // As between vectors of different sizes, as in AsVector128(Vector4), is not meant
            if (parameters.Length != 1 ||
                !parameters[0].ParameterType.IsGenericType ||
                !method.ReturnType.IsGenericType ||
                parameters[0].ParameterType.GetGenericTypeDefinition() !=
                method.ReturnType.GetGenericTypeDefinition())
            {
                return false;
            }
            types = (parameters[0].ParameterType, method.ReturnType);
            return true;
        }

        /// <summary>
        /// Gives a vector local the type that most of its accesses want, and leaves out the calls
        /// that change the type of what was loaded or is to be stored.
        /// </summary>
        private void RetypeLocals()
        {
            var instructions = body.Instructions;
            var localTypes = body.Locals;
            var retyping = new (Type From, Type To)?[instructions.Count];
            var calls = new Dictionary<(Type From, Type To), Instruction>();
            for (int i = 0; i < retyping.Length; ++i)
            {
                if (!IsRetyping(instructions[i], out var types))
                    continue;
                retyping[i] = types;
                calls[types] = instructions[i];
            }
            if (calls.Count < 1)
                return;

            // The type an access wants: that of the operation behind the change of type
            Type? Wanted(int i)
            {
                var instruction = instructions[i];
                var type = localTypes[instruction.Index];
                if ((LocalOperation)instruction.Integer == LocalOperation.Load)
                {
                    return i + 1 < retyping.Length &&
                        retyping[i + 1] is { } next && next.From == type ? next.To : null;
                }
                return i > 0 && retyping[i - 1] is { } last && last.To == type
                    ? last.From
                    : null;
            }

            var accesses = new int[localTypes.Count];
            var wishes = new Dictionary<(int Local, Type Type), int>();
            for (int i = 0; i < retyping.Length; ++i)
            {
                var instruction = instructions[i];
                if (instruction.Kind != Kind.Local)
                    continue;
                // Nobody knows what happens behind an address: such a local keeps its type
                if ((LocalOperation)instruction.Integer == LocalOperation.LoadAddress)
                    accesses[instruction.Index] = int.MaxValue / 2;
                ++accesses[instruction.Index];
                if (Wanted(i) is { } type)
                {
                    var wish = (instruction.Index, type);
                    wishes[wish] = wishes.TryGetValue(wish, out int count) ? count + 1 : 1;
                }
            }

            // An access that wants another type needs such a call from then on
            var newTypes = new Type?[localTypes.Count];
            foreach (var ((local, type), count) in wishes)
            {
                var oldType = localTypes[local];
                if (2L * count > accesses[local] &&
                    calls.ContainsKey((oldType, type)) &&
                    calls.ContainsKey((type, oldType)))
                {
                    newTypes[local] = type;
                }
            }

            // Is this an access to a local with a new type, which is the one it wants?
            bool Fits(int i, LocalOperation operation) =>
                i >= 0 && i < retyping.Length &&
                instructions[i].Kind == Kind.Local &&
                (LocalOperation)instructions[i].Integer == operation &&
                newTypes[instructions[i].Index] is { } type &&
                Wanted(i) == type;

            var result = new List<Instruction>(instructions.Count);
            void Change(Type from, Type to)
            {
                if (from != to)
                    result.Add(calls[(from, to)]);
            }
            for (int i = 0; i < retyping.Length; ++i)
            {
                var instruction = instructions[i];
                if (retyping[i] is { } types)
                {
                    Change(
                        Fits(i - 1, LocalOperation.Load) ? types.To : types.From,
                        Fits(i + 1, LocalOperation.Store) ? types.From : types.To);
                }
                else if (instruction.Kind == Kind.Local &&
                    newTypes[instruction.Index] is { } newType)
                {
                    var oldType = localTypes[instruction.Index];
                    var operation = (LocalOperation)instruction.Integer;
                    bool fits = Fits(i, operation);
                    if (!fits && operation == LocalOperation.Store)
                        Change(oldType, newType);
                    result.Add(instruction);
                    if (!fits && operation == LocalOperation.Load)
                        Change(newType, oldType);
                }
                else
                {
                    result.Add(instruction);
                }
            }

            instructions.Clear();
            instructions.AddRange(result);
            for (int i = 0; i < newTypes.Length; ++i)
                localTypes[i] = newTypes[i] ?? localTypes[i];
        }

        /// <summary>
        /// Leaves the values on the stack that are stored, loaded at once and then never again.
        /// </summary>
        private void KeepOnStack()
        {
            var instructions = body.Instructions;

            // A local is short-lived when every stretch of code without a jump target or a jump stores
            // it before it loads it: then nobody needs its value past the end of such a stretch.
            // Small numbers are left alone: a store cuts them to the size of their local.
            var shortLived = body.Locals.Select(type =>
                type.IsValueType && !type.IsPrimitive && !type.IsEnum).ToArray();
            var storedIn = new int[body.Locals.Count];
            int stretch = 1;
            foreach (var instruction in instructions)
            {
                if (EndsStretch(instruction))
                {
                    ++stretch;
                }
                else if (instruction.Kind == Kind.Local)
                {
                    switch ((LocalOperation)instruction.Integer)
                    {
                        case LocalOperation.Store:
                            storedIn[instruction.Index] = stretch;
                            break;
                        case LocalOperation.Load
                            when storedIn[instruction.Index] == stretch:
                            break;
                        default:
                            shortLived[instruction.Index] = false;
                            break;
                    }
                }
            }

            // Backwards, to know whether a value is loaded again in its stretch
            var loadedLater = new HashSet<int>();
            for (int i = instructions.Count - 1; i >= 0; --i)
            {
                var instruction = instructions[i];
                if (EndsStretch(instruction))
                {
                    loadedLater.Clear();
                    continue;
                }
                if (instruction.Kind != Kind.Local)
                    continue;

                int local = instruction.Index;
                if ((LocalOperation)instruction.Integer == LocalOperation.Store)
                {
                    loadedLater.Remove(local);
                    continue;
                }
                if (shortLived[local] &&
                    !loadedLater.Contains(local) &&
                    i > 0 &&
                    instructions[i - 1] is { Kind: Kind.Local } store &&
                    store.Index == local &&
                    (LocalOperation)store.Integer == LocalOperation.Store)
                {
                    instructions[i] = instructions[i - 1] = new(Kind.Removed);
                    --i;
                    continue;
                }
                loadedLater.Add(local);
            }

            static bool EndsStretch(in Instruction instruction) =>
                instruction.Kind is Kind.Mark or Kind.Branch or Kind.Switch ||
                instruction.Kind == Kind.Plain &&
                instruction.OpCode.FlowControl is not (FlowControl.Next or FlowControl.Meta);
        }

        /// <summary>
        /// Declares the locals that are used, the most used ones first.
        /// </summary>
        private ILLocal[] DeclareLocals()
        {
            var uses = new int[body.Locals.Count];
            foreach (var instruction in body.Instructions)
            {
                if (instruction.Kind == Kind.Local)
                    ++uses[instruction.Index];
            }

            var result = new ILLocal[uses.Length];
            foreach (int local in Enumerable.Range(0, uses.Length)
                .Where(local => uses[local] > 0)
                .OrderByDescending(local => uses[local]))
            {
                result[local] = target.DeclareLocal(body.Locals[local]);
            }
            return result;
        }

        /// <summary cref="IILEmitter.Finish"/>
        public void Finish()
        {
            RetypeLocals();
            KeepOnStack();
            var locals = DeclareLocals();
            var labels = new ILLabel[body.NumLabels];
            for (int i = 0; i < labels.Length; ++i)
                labels[i] = target.DeclareLabel();

            foreach (var instruction in body.Instructions)
            {
                int index = instruction.Index;
                object? operand = instruction.Operand;
                switch (instruction.Kind)
                {
                    case Kind.Plain:
                        target.Emit(instruction.OpCode);
                        break;
                    case Kind.Mark:
                        target.MarkLabel(labels[index]);
                        break;
                    case Kind.Local:
                        target.Emit((LocalOperation)instruction.Integer, locals[index]);
                        break;
                    case Kind.Argument:
                        target.Emit((ArgumentOperation)instruction.Integer, index);
                        break;
                    case Kind.Call:
                        target.EmitCall((MethodInfo)operand!);
                        break;
                    case Kind.NewObject:
                        target.EmitNewObject((ConstructorInfo)operand!);
                        break;
                    case Kind.Alloca:
                        target.EmitAlloca(index);
                        break;
                    case Kind.String:
                        target.EmitConstant((string)operand!);
                        break;
                    case Kind.Int32:
                        target.EmitConstant(index);
                        break;
                    case Kind.Int64:
                        target.EmitConstant(instruction.Integer);
                        break;
                    case Kind.Float32:
                        target.EmitConstant(Interop.IntAsFloat(unchecked((uint)index)));
                        break;
                    case Kind.Float64:
                        target.EmitConstant(instruction.Float);
                        break;
                    case Kind.Branch:
                        target.Emit(instruction.OpCode, labels[index]);
                        break;
                    case Kind.Type:
                        target.Emit(instruction.OpCode, (Type)operand!);
                        break;
                    case Kind.Field:
                        target.Emit(instruction.OpCode, (FieldInfo)operand!);
                        break;
                    case Kind.Switch:
                        target.EmitSwitch(
                            ((ILLabel[])operand!).Select(label => labels[label.Index]).ToArray());
                        break;
                    case Kind.WriteLine:
                        target.EmitWriteLine((string)operand!);
                        break;
                }
            }
            target.Finish();

            int size = target.Generator.ILOffset;
            int count = 0, uses = 0, blocks = 1;
            foreach (var instruction in body.Instructions)
            {
                if (instruction.Kind is not (Kind.Mark or Kind.Removed))
                    ++count;
                if (instruction.Kind is Kind.Local or Kind.Argument)
                    ++uses;
                if (instruction.Kind is Kind.Mark or Kind.Branch or Kind.Switch)
                    ++blocks;
            }
            int numLocals = body.Locals.Count;
            body.JitLimit =
                size > 60_000 ? $"{size:N0} bytes of IL, 60,000 at most" :
                count > 20_000 ? $"{count:N0} instructions, 20,000 at most" :
                uses > 8_000 ? $"{uses:N0} uses of locals, 8,000 at most" :
                numLocals > 2_000 ? $"{numLocals:N0} locals, 2,000 at most" :
                blocks > 2_000 ? $"{blocks:N0} blocks, 2,000 at most" :
                null;
        }

        #endregion
    }
}
