// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 SpawnDev
//
// File: DelegateSpecializationRewriter.MethodRewriter.cs
//
// Rewrites the IL of a single method for DelegateSpecializationRewriter.
// ---------------------------------------------------------------------------------------

using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;

namespace ILGPU.Runtime
{
    partial class DelegateSpecializationRewriter
    {
        /// <summary>
        /// Rewrites a method: its delegate parameters disappear, and what was called through
        /// them is called directly.
        /// </summary>
        /// <remarks>
        /// The evaluation stack and the locals are followed through the whole method first, so
        /// that each instruction knows which of its operands are delegates. Those exist while
        /// rewriting only: no instruction is written that loads, copies or stores one.
        /// </remarks>
        private sealed class MethodRewriter
        {
            #region Nested Types

            /// <summary>
            /// An instruction of the original method, in its long form.
            /// </summary>
            private readonly record struct Instruction(
                int Offset,
                OpCode OpCode,
                object? Operand);

            /// <summary>
            /// What is on the evaluation stack and in the locals in front of an instruction.
            /// </summary>
            private readonly record struct State(int[] Stack, int[] Locals);

            #endregion

            #region Static

            /// <summary>
            /// Stands for all values that are not delegates.
            /// </summary>
            private const int Ordinary = -1;

            /// <summary>
            /// Stands for a delegate that is not known, since it depends on the way through the
            /// method.
            /// </summary>
            private const int Unknown = -2;

            private static readonly Dictionary<short, OpCode> OpCodesByValue =
                typeof(OpCodes)
                    .GetFields(BindingFlags.Public | BindingFlags.Static)
                    .Select(field => (OpCode)field.GetValue(null)!)
                    .ToDictionary(opCode => opCode.Value);

            /// <summary>
            /// Returns the number of values that an operation code takes from the stack.
            /// </summary>
            private static int GetPopCount(OpCode opCode) =>
                opCode.StackBehaviourPop switch
                {
                    StackBehaviour.Pop0 => 0,
                    StackBehaviour.Pop1 or
                    StackBehaviour.Popi or
                    StackBehaviour.Popref => 1,
                    StackBehaviour.Pop1_pop1 or
                    StackBehaviour.Popi_pop1 or
                    StackBehaviour.Popi_popi or
                    StackBehaviour.Popi_popi8 or
                    StackBehaviour.Popi_popr4 or
                    StackBehaviour.Popi_popr8 or
                    StackBehaviour.Popref_pop1 or
                    StackBehaviour.Popref_popi => 2,
                    _ => 3
                };

            /// <summary>
            /// Returns the number of values that an operation code puts onto the stack.
            /// </summary>
            private static int GetPushCount(OpCode opCode) =>
                opCode.StackBehaviourPush switch
                {
                    StackBehaviour.Push0 => 0,
                    StackBehaviour.Push1_push1 => 2,
                    _ => 1
                };

            private static bool IsDelegateType(Type type) =>
                typeof(Delegate).IsAssignableFrom(type) || type.IsDelegateSpecializedType();

            #endregion

            #region Instance

            private readonly MethodInfo method;
            private readonly Dictionary<int, MethodInfo> targets;
            private readonly MethodRewriter? caller;
            private readonly MethodBody body;
            private readonly int codeSize;

            private readonly List<Instruction> instructions = new();
            private readonly Dictionary<int, int> indices = new();
            private readonly State?[] states;
            private readonly Stack<int> toVisit = new();
            private readonly Dictionary<int, Label> labels = new();
            private readonly int[] newArguments;
            private readonly bool[] isDelegateLocal;
            private LocalBuilder[] newLocals = Array.Empty<LocalBuilder>();

            [UnconditionalSuppressMessage("Trimming", "IL2026",
                Justification = TrimmingAnnotations.ILFrontend)]
            public MethodRewriter(
                MethodInfo originalMethod,
                Dictionary<int, MethodInfo> targetMethods,
                MethodRewriter? parent)
            {
                method = originalMethod;
                targets = targetMethods;
                caller = parent;
                body = method.GetMethodBody() ??
                    throw new NotSupportedException(string.Format(
                        ErrorMessages.NativeMethodNotSupported,
                        method.Name));

                newArguments = new int[method.GetParameters().Length];
                for (int i = 0, next = 0; i < newArguments.Length; ++i)
                    newArguments[i] = targets.ContainsKey(i) ? -1 : next++;
                isDelegateLocal = body.LocalVariables
                    .OrderBy(local => local.LocalIndex)
                    .Select(local => IsDelegateType(local.LocalType))
                    .ToArray();

                var il = body.GetILAsByteArray() ?? Array.Empty<byte>();
                codeSize = il.Length;
                Read(il);
                states = new State?[instructions.Count];
            }

            #endregion

            #region Methods

            private NotSupportedException GetException(string reason) =>
                new NotSupportedException(string.Format(
                    ErrorMessages.NotSupportedDelegateUse,
                    method.Name,
                    reason));

            /// <summary>
            /// Reads all instructions.
            /// </summary>
            [UnconditionalSuppressMessage("Trimming", "IL2026",
                Justification = TrimmingAnnotations.ILFrontend)]
            private void Read(byte[] il)
            {
                var module = method.Module;
                var typeArguments = method.DeclaringType?.GetGenericArguments();
                var methodArguments = method.GetGenericArguments();
                int position = 0;
                int ReadInt()
                {
                    int value = BitConverter.ToInt32(il, position);
                    position += sizeof(int);
                    return value;
                }

                while (position < il.Length)
                {
                    int offset = position;
                    short value = il[position++];
                    if (value == 0xFE)
                        value = unchecked((short)(0xFE00 | il[position++]));
                    if (!OpCodesByValue.TryGetValue(value, out var opCode))
                    {
                        throw new NotSupportedException(string.Format(
                            ErrorMessages.NotSupportedILInstruction,
                            value));
                    }
                    object? operand = null;
                    switch (opCode.OperandType)
                    {
                        case OperandType.InlineNone:
                            break;
                        case OperandType.ShortInlineI:
                            operand = il[position++];
                            break;
                        case OperandType.ShortInlineVar:
                            operand = (int)il[position++];
                            break;
                        case OperandType.InlineVar:
                            operand = (int)BitConverter.ToUInt16(il, position);
                            position += sizeof(ushort);
                            break;
                        case OperandType.InlineI:
                            operand = ReadInt();
                            break;
                        case OperandType.InlineI8:
                            operand = BitConverter.ToInt64(il, position);
                            position += sizeof(long);
                            break;
                        case OperandType.ShortInlineR:
                            operand = BitConverter.ToSingle(il, position);
                            position += sizeof(float);
                            break;
                        case OperandType.InlineR:
                            operand = BitConverter.ToDouble(il, position);
                            position += sizeof(double);
                            break;
                        case OperandType.ShortInlineBrTarget:
                            operand = (sbyte)il[position] + ++position;
                            break;
                        case OperandType.InlineBrTarget:
                            operand = ReadInt() + position;
                            break;
                        case OperandType.InlineSwitch:
                            var offsets = new int[ReadInt()];
                            int end = position + offsets.Length * sizeof(int);
                            for (int i = 0; i < offsets.Length; ++i)
                                offsets[i] = ReadInt() + end;
                            operand = offsets;
                            break;
                        case OperandType.InlineString:
                            operand = module.ResolveString(ReadInt());
                            break;
                        default:
                            // Methods, fields, types and their tokens. In a generic kernel
                            // they depend on its type arguments
                            if (opCode == OpCodes.Calli)
                                throw GetException(opCode.Name!);
                            operand = module.ResolveMember(
                                ReadInt(),
                                typeArguments,
                                methodArguments);
                            break;
                    }
                    indices.Add(offset, instructions.Count);
                    instructions.Add(Normalize(offset, opCode, operand));
                }
            }

            /// <summary>
            /// Creates an instruction in its long form. The code gets longer, and a short branch
            /// could no longer reach its target.
            /// </summary>
            private static Instruction Normalize(
                int offset,
                OpCode opCode,
                object? operand)
            {
                int value = opCode.Value;
                int GetIndex(OpCode first) => value - first.Value;
                if (value >= OpCodes.Ldarg_0.Value && value <= OpCodes.Ldarg_3.Value)
                    return new(offset, OpCodes.Ldarg, GetIndex(OpCodes.Ldarg_0));
                if (value >= OpCodes.Ldloc_0.Value && value <= OpCodes.Ldloc_3.Value)
                    return new(offset, OpCodes.Ldloc, GetIndex(OpCodes.Ldloc_0));
                if (value >= OpCodes.Stloc_0.Value && value <= OpCodes.Stloc_3.Value)
                    return new(offset, OpCodes.Stloc, GetIndex(OpCodes.Stloc_0));
                if (opCode == OpCodes.Leave_S)
                    return new(offset, OpCodes.Leave, operand);
                if (opCode.OperandType == OperandType.ShortInlineBrTarget)
                {
                    // The long forms follow in the same order
                    int distance = OpCodes.Br.Value - OpCodes.Br_S.Value;
                    return new(
                        offset,
                        OpCodesByValue[(short)(value + distance)],
                        operand);
                }
                if (opCode == OpCodes.Ldarg_S)
                    opCode = OpCodes.Ldarg;
                else if (opCode == OpCodes.Ldarga_S)
                    opCode = OpCodes.Ldarga;
                else if (opCode == OpCodes.Starg_S)
                    opCode = OpCodes.Starg;
                else if (opCode == OpCodes.Ldloc_S)
                    opCode = OpCodes.Ldloc;
                else if (opCode == OpCodes.Ldloca_S)
                    opCode = OpCodes.Ldloca;
                else if (opCode == OpCodes.Stloc_S)
                    opCode = OpCodes.Stloc;
                return new(offset, opCode, operand);
            }

            /// <summary>
            /// Creates the specialized method.
            /// </summary>
            public MethodInfo Rewrite()
            {
                for (var parent = caller; parent != null; parent = parent.caller)
                {
                    if (parent.method == method)
                        throw GetException("recursion");
                }

                // Follow the delegates through the method until nothing changes any more
                Flow(
                    0,
                    new List<int>(),
                    isDelegateLocal
                        .Select(isDelegate => isDelegate ? Unknown : Ordinary)
                        .ToArray());
                while (toVisit.Count > 0)
                    Process(toVisit.Pop(), null);

                // Write the new method
                var parameters = method.GetParameters();
                string name = method.Name + "_Specialized";
                var typeBuilder = DefineType(method, targets);
                var methodBuilder = typeBuilder.DefineMethod(
                    name,
                    MethodAttributes.Public | MethodAttributes.Static,
                    method.ReturnType,
                    parameters
                        .Where((_, index) => newArguments[index] >= 0)
                        .Select(parameter => parameter.ParameterType)
                        .ToArray());
                methodBuilder.SetImplementationFlags(
                    method.GetMethodImplementationFlags());

                var il = methodBuilder.GetILGenerator();
                newLocals = body.LocalVariables
                    .OrderBy(local => local.LocalIndex)
                    .Select(local => il.DeclareLocal(
                        // Never used: ILGPU does not accept locals of a delegate type
                        isDelegateLocal[local.LocalIndex] ? typeof(int) : local.LocalType,
                        local.IsPinned))
                    .ToArray();
                foreach (int target in labels.Keys.ToArray())
                    labels[target] = il.DefineLabel();
                for (int i = 0; i < instructions.Count; ++i)
                {
                    int offset = instructions[i].Offset;
                    WriteBlocks(il, offset);
                    if (labels.TryGetValue(offset, out var label))
                        il.MarkLabel(label);
                    if (states[i] != null)
                        Process(i, il);
                }
                WriteBlocks(il, codeSize);

                return typeBuilder.CreateType()!.GetMethod(
                    name,
                    BindingFlags.Public | BindingFlags.Static)!;
            }

            /// <summary>
            /// Begins and ends the blocks for exceptions at an offset.
            /// </summary>
            private void WriteBlocks(ILGenerator il, int offset)
            {
                if (body.ExceptionHandlingClauses.Count < 1)
                    return;
                var blocks = body.ExceptionHandlingClauses
                    .GroupBy(clause => (clause.TryOffset, clause.TryLength))
                    .Select(group => (
                        Start: group.Key.TryOffset,
                        End: group.Max(clause =>
                            clause.HandlerOffset + clause.HandlerLength),
                        Clauses: group))
                    .ToArray();
                // The inner ones end first and begin last
                foreach (var _ in blocks.Where(block => block.End == offset))
                    il.EndExceptionBlock();
                foreach (var clause in body.ExceptionHandlingClauses)
                {
                    if (clause.HandlerOffset != offset)
                        continue;
                    switch (clause.Flags)
                    {
                        case ExceptionHandlingClauseOptions.Finally:
                            il.BeginFinallyBlock();
                            break;
                        case ExceptionHandlingClauseOptions.Fault:
                            il.BeginFaultBlock();
                            break;
                        case ExceptionHandlingClauseOptions.Clause:
                            il.BeginCatchBlock(clause.CatchType!);
                            break;
                        default:
                            throw GetException("catch ... when");
                    }
                }
                foreach (var _ in blocks.Where(block => block.Start == offset))
                    il.BeginExceptionBlock();
            }

            /// <summary>
            /// Goes on at an offset with the given values.
            /// </summary>
            private void Flow(int offset, List<int> stack, int[] locals)
            {
                int index = indices[offset];
                if (states[index] is not { } state)
                {
                    states[index] = new State(stack.ToArray(), (int[])locals.Clone());
                    toVisit.Push(index);
                    return;
                }
                if (state.Stack.Length != stack.Count)
                    throw GetException("evaluation stack");
                bool changed = false;
                for (int i = 0; i < state.Stack.Length; ++i)
                    Merge(ref state.Stack[i], stack[i]);
                for (int i = 0; i < locals.Length; ++i)
                    Merge(ref state.Locals[i], locals[i]);
                if (changed)
                    toVisit.Push(index);

                void Merge(ref int value, int other)
                {
                    if (value == other || value == Unknown)
                        return;
                    value = Unknown;
                    changed = true;
                }
            }

            /// <summary>
            /// Follows the delegates through an instruction, or writes it.
            /// </summary>
            /// <param name="index">The index of the instruction.</param>
            /// <param name="il">The generator, or null while following.</param>
            private void Process(int index, ILGenerator? il)
            {
                var (offset, opCode, operand) = instructions[index];
                var stack = new List<int>(states[index]!.Value.Stack);
                var locals = (int[])states[index]!.Value.Locals.Clone();

                int Pop()
                {
                    int value = stack[^1];
                    stack.RemoveAt(stack.Count - 1);
                    return value;
                }
                void PopOrdinary(int count)
                {
                    for (; count > 0; --count)
                    {
                        if (Pop() != Ordinary)
                            throw GetException(opCode.Name!);
                    }
                }
                void Jump(int target)
                {
                    if (il != null)
                        return;
                    labels.TryAdd(target, default);
                    Flow(target, stack, locals);
                }

                bool goesOn = true;
                if (opCode == OpCodes.Ldarg || opCode == OpCodes.Ldarga)
                {
                    int argument = (int)operand!;
                    stack.Add(targets.ContainsKey(argument) ? argument : Ordinary);
                    if (stack[^1] == Ordinary)
                        WriteArgument(il, opCode, argument);
                }
                else if (opCode == OpCodes.Starg)
                {
                    PopOrdinary(1);
                    WriteArgument(il, opCode, (int)operand!);
                }
                else if (opCode == OpCodes.Ldloc || opCode == OpCodes.Ldloca)
                {
                    int local = (int)operand!;
                    stack.Add(locals[local]);
                    if (!isDelegateLocal[local])
                        il?.Emit(opCode, newLocals[local]);
                }
                else if (opCode == OpCodes.Stloc)
                {
                    int local = (int)operand!;
                    if (isDelegateLocal[local])
                    {
                        locals[local] = Pop();
                        if (locals[local] == Ordinary)
                            throw GetException(opCode.Name!);
                    }
                    else
                    {
                        PopOrdinary(1);
                        il?.Emit(opCode, newLocals[local]);
                    }
                }
                else if (stack.Count > 0 && stack[^1] != Ordinary && (
                    opCode == OpCodes.Dup ||
                    opCode == OpCodes.Pop ||
                    opCode == OpCodes.Ldobj ||
                    opCode == OpCodes.Ldind_Ref))
                {
                    // Copies of a delegate or its address
                    if (opCode == OpCodes.Dup)
                        stack.Add(stack[^1]);
                    else if (opCode == OpCodes.Pop)
                        Pop();
                }
                else if (stack.Count > 0 && stack[^1] != Ordinary && (
                    opCode == OpCodes.Brtrue ||
                    opCode == OpCodes.Brfalse))
                {
                    // A delegate is never null
                    if (Pop() == Unknown)
                        throw GetException(opCode.Name!);
                    if (opCode == OpCodes.Brtrue)
                    {
                        Jump((int)operand!);
                        il?.Emit(OpCodes.Br, labels[(int)operand!]);
                        goesOn = false;
                    }
                }
                else if (operand is MethodBase callee && opCode.FlowControl == FlowControl.Call)
                    ProcessCall(il, opCode, callee, stack);
                else if (opCode == OpCodes.Ret)
                {
                    PopOrdinary(method.ReturnType == typeof(void) ? 0 : 1);
                    il?.Emit(opCode);
                    goesOn = false;
                }
                else if (opCode == OpCodes.Leave)
                {
                    stack.Clear();
                    int target = (int)operand!;
                    Jump(target);
                    il?.Emit(opCode, labels[target]);
                    goesOn = false;
                }
                else if (operand is int[] cases)
                {
                    PopOrdinary(1);
                    foreach (int target in cases)
                        Jump(target);
                    il?.Emit(opCode, cases.Select(target => labels[target]).ToArray());
                }
                else
                {
                    PopOrdinary(GetPopCount(opCode));
                    for (int i = GetPushCount(opCode); i > 0; --i)
                        stack.Add(Ordinary);
                    if (opCode.OperandType == OperandType.InlineBrTarget)
                    {
                        Jump((int)operand!);
                        il?.Emit(opCode, labels[(int)operand!]);
                    }
                    else if (il != null)
                        Write(il, opCode, operand);
                    goesOn = opCode.FlowControl is not
                        (FlowControl.Branch or FlowControl.Throw or FlowControl.Return);
                }

                if (il != null)
                    return;
                if (goesOn)
                    Flow(instructions[index + 1].Offset, stack, locals);

                // The code of the blocks around this instruction can follow everywhere. It is
                // the locals behind a block's last instruction that count most
                foreach (var clause in body.ExceptionHandlingClauses)
                {
                    if (offset < clause.TryOffset ||
                        offset >= clause.TryOffset + clause.TryLength)
                        continue;
                    var handlerStack = new List<int>();
                    if (clause.Flags == ExceptionHandlingClauseOptions.Clause)
                        handlerStack.Add(Ordinary);
                    Flow(clause.HandlerOffset, handlerStack, locals);
                }
            }

            /// <summary>
            /// Follows the delegates through a call, or writes it.
            /// </summary>
            private void ProcessCall(
                ILGenerator? il,
                OpCode opCode,
                MethodBase callee,
                List<int> stack)
            {
                bool isNew = opCode == OpCodes.Newobj;
                bool hasInstance = !callee.IsStatic && !isNew;
                int count = callee.GetParameters().Length + (hasInstance ? 1 : 0);
                var arguments = stack.GetRange(stack.Count - count, count);
                stack.RemoveRange(stack.Count - count, count);
                int instance = hasInstance ? arguments[0] : Ordinary;
                var type = callee.DeclaringType;

                // The delegate of a specialization: both stand for the same here
                if (instance != Ordinary &&
                    type != null &&
                    type.IsDelegateSpecializedType() &&
                    callee.Name == "get_Value")
                {
                    stack.Add(instance);
                    return;
                }

                if (instance != Ordinary &&
                    typeof(Delegate).IsAssignableFrom(type) &&
                    callee.Name == "Invoke")
                {
                    callee = GetTarget(instance);
                    opCode = OpCodes.Call;
                    arguments.RemoveAt(0);
                    instance = Ordinary;
                }

                if (arguments.Any(argument => argument != Ordinary))
                {
                    if (callee is not MethodInfo { IsStatic: true } specialized)
                        throw GetException(callee.Name);
                    var calleeTargets = new Dictionary<int, MethodInfo>();
                    for (int i = 0; i < arguments.Count; ++i)
                    {
                        if (arguments[i] != Ordinary)
                            calleeTargets.Add(i, GetTarget(arguments[i]));
                    }
                    if (il != null)
                    {
                        callee = new MethodRewriter(
                            specialized,
                            calleeTargets,
                            this).Rewrite();
                    }
                }

                if (callee is MethodInfo info)
                    il?.EmitCall(opCode, info, null);
                else
                    il?.Emit(opCode, (ConstructorInfo)callee);
                if (isNew || callee is MethodInfo result && result.ReturnType != typeof(void))
                    stack.Add(Ordinary);
            }

            /// <summary>
            /// Returns the method that a delegate calls.
            /// </summary>
            private MethodInfo GetTarget(int value) =>
                value != Unknown
                ? targets[value]
                : throw GetException("a delegate that is chosen at run time");

            /// <summary>
            /// Writes an access to a parameter, which can have another index now.
            /// </summary>
            private void WriteArgument(ILGenerator? il, OpCode opCode, int argument)
            {
                int index = newArguments[argument];
                if (index < 0)
                    throw GetException(opCode.Name!);
                if (il == null)
                    return;
                if (index > byte.MaxValue)
                    il.Emit(opCode, (short)index);
                else
                {
                    il.Emit(
                        opCode == OpCodes.Ldarg
                        ? OpCodes.Ldarg_S
                        : opCode == OpCodes.Ldarga ? OpCodes.Ldarga_S : OpCodes.Starg_S,
                        (byte)index);
                }
            }

            /// <summary>
            /// Writes an instruction as it was.
            /// </summary>
            private static void Write(ILGenerator il, OpCode opCode, object? operand)
            {
                switch (operand)
                {
                    case null:
                        il.Emit(opCode);
                        break;
                    case byte value:
                        il.Emit(opCode, value);
                        break;
                    case int value:
                        il.Emit(opCode, value);
                        break;
                    case long value:
                        il.Emit(opCode, value);
                        break;
                    case float value:
                        il.Emit(opCode, value);
                        break;
                    case double value:
                        il.Emit(opCode, value);
                        break;
                    case string value:
                        il.Emit(opCode, value);
                        break;
                    case Type type:
                        il.Emit(opCode, type);
                        break;
                    case FieldInfo field:
                        il.Emit(opCode, field);
                        break;
                    case MethodInfo info:
                        il.Emit(opCode, info);
                        break;
                    case ConstructorInfo constructor:
                        il.Emit(opCode, constructor);
                        break;
                    default:
                        throw new NotSupportedException(string.Format(
                            ErrorMessages.NotSupportedILInstruction,
                            opCode));
                }
            }

            #endregion
        }
    }
}
