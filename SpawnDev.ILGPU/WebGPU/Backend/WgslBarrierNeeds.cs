using global::ILGPU.IR;
using global::ILGPU.IR.Types;
using global::ILGPU.IR.Values;
using System;
using System.Collections.Generic;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>The kinds of memory that a barrier of a kernel has to order.</summary>
    [Flags]
    internal enum WgslBarrierKinds
    {
        /// <summary>None: no thread can tell whether the others waited here.</summary>
        None = 0,
        /// <summary>Workgroup (shared) memory: <c>workgroupBarrier()</c>.</summary>
        Workgroup = 1,
        /// <summary>Storage buffers: <c>storageBarrier()</c>.</summary>
        Storage = 2,
        /// <summary>Both.</summary>
        All = Workgroup | Storage,
    }

    /// <summary>
    /// Finds out which of WGSL's two barriers each <c>Group.Barrier()</c> of a kernel needs.
    /// </summary>
    /// <remarks>
    /// Each of WGSL's barriers makes the whole group wait and orders one kind of memory: <c>workgroupBarrier()</c> the shared memory,
    /// <c>storageBarrier()</c> the buffers (WGSL specification, "Memory Semantics"). ILGPU's barrier orders both, so it was written as both,
    /// and the group waited twice. Most barriers stand between accesses to one kind only: the ones inside a scan, for example, to shared memory.
    /// <para>
    /// A barrier has to order a kind of memory when a thread can have used it since the barrier before, another one can use it after this one,
    /// and one of the two writes. Paths through loops count, and what called functions do. Everything this class does not know (an address
    /// loaded from a variable, a debug output) counts as a write to both kinds. Buffers are not told apart: two views may show the same memory.
    /// </para>
    /// </remarks>
    internal static class WgslBarrierNeeds
    {
        [Flags]
        private enum Access
        {
            None = 0,
            ReadShared = 1,
            WriteShared = 2,
            ReadStorage = 4,
            WriteStorage = 8,
            Shared = ReadShared | WriteShared,
            Storage = ReadStorage | WriteStorage,
            All = Shared | Storage,
            // Memory a function gets from its caller
            ReadArgument = 16,
            WriteArgument = 32,
            Argument = ReadArgument | WriteArgument,
            Reads = ReadShared | ReadStorage | ReadArgument,
            Writes = WriteShared | WriteStorage | WriteArgument,
        }

        /// <summary>Returns the kinds of memory that every group-level barrier of a method has to order.</summary>
        /// <param name="method">The kernel, as its code is written.</param>
        public static Dictionary<Value, WgslBarrierKinds> Of(Method method)
        {
            var result = new Dictionary<Value, WgslBarrierKinds>();
            if (!HasGroupBarrier(method)) return result;

            // The values of each block that matter, those that touch memory or make the group wait, with what they touch. What a block does
            // to memory in the whole of it, and before it on any path since a barrier, and after it.
            var steps = new List<(BasicBlock Block, List<(Value Value, Access Access)> Values)>();
            var own = new Dictionary<BasicBlock, Access>();
            var entryPending = new Dictionary<BasicBlock, Access>();
            var later = new Dictionary<BasicBlock, Access>();
            var known = new Known(method, new Dictionary<Method, Access>(), new Dictionary<Value, Access>());
            foreach (var block in method.Blocks)
            {
                Access all = Access.None;
                var values = new List<(Value, Access)>();
                foreach (var entry in block)
                {
                    var access = AccessOf(entry.Value, known);
                    if (access == Access.None && !IsGroupBarrier(entry.Value) && entry.Value is not Broadcast) continue;
                    values.Add((entry.Value, access));
                    all |= access;
                }
                steps.Add((block, values));
                own[block] = all;
                entryPending[block] = later[block] = Access.None;
            }

            for (bool changed = true; changed;)
            {
                changed = false;
                foreach (var (block, values) in steps)
                {
                    Access pending = entryPending[block];
                    foreach (var (value, access) in values) pending = After(value, access, pending);
                    Access ahead = later[block];
                    foreach (var next in block.CurrentSuccessors)
                    {
                        if ((entryPending[next] | pending) != entryPending[next])
                        {
                            entryPending[next] |= pending;
                            changed = true;
                        }
                        ahead |= own[next] | later[next];
                    }
                    if (ahead == later[block]) continue;
                    later[block] = ahead;
                    changed = true;
                }
            }

            foreach (var (block, values) in steps)
            {
                // The accesses behind each value of the block, from its end on
                var ahead = new Access[values.Count];
                Access behind = later[block];
                for (int i = values.Count - 1; i >= 0; i--)
                {
                    ahead[i] = behind;
                    behind |= values[i].Access;
                }
                Access pending = entryPending[block];
                for (int i = 0; i < values.Count; i++)
                {
                    var (value, access) = values[i];
                    if (IsGroupBarrier(value))
                        result[value] =
                            (Conflict(pending, ahead[i], Access.ReadShared, Access.WriteShared) ? WgslBarrierKinds.Workgroup : WgslBarrierKinds.None) |
                            (Conflict(pending, ahead[i], Access.ReadStorage, Access.WriteStorage) ? WgslBarrierKinds.Storage : WgslBarrierKinds.None);
                    pending = After(value, access, pending);
                }
            }
            return result;
        }

        private static bool HasGroupBarrier(Method method)
        {
            foreach (var block in method.Blocks)
                foreach (var entry in block)
                    if (IsGroupBarrier(entry.Value)) return true;
            return false;
        }

        /// <summary>What is known already: the accesses of functions, and the memory of addresses.</summary>
        private sealed record Known(Method Kernel, Dictionary<Method, Access> Methods, Dictionary<Value, Access> Addresses);

        private static bool Conflict(Access before, Access after, Access read, Access write) =>
            (before & write) != 0 && (after & (read | write)) != 0 || (before & read) != 0 && (after & write) != 0;

        private static bool IsGroupBarrier(Value value) => value is global::ILGPU.IR.Values.Barrier { Kind: BarrierKind.GroupLevel } or PredicateBarrier;

        /// <summary>The accesses since the last barrier behind <paramref name="value"/>, which touches <paramref name="access"/> itself.</summary>
        private static Access After(Value value, Access access, Access pending) =>
            // What a barrier does not order has no counterpart after it, so there is nothing to keep either
            IsGroupBarrier(value) ? Access.None
            // Written with two workgroup barriers, and nothing for the buffers
            : value is Broadcast { Kind: BroadcastKind.GroupLevel } ? pending & ~Access.Shared
            : pending | access;

        private static Access AccessOf(Value value, Known known)
        {
            switch (value)
            {
                case Load load:
                    return Behind(load.Source, known) & Access.Reads;
                case Store store:
                    return Behind(store.Target, known) & Access.Writes;
                case AtomicValue atomic:
                    return Behind(atomic.Target, known);
                case Alloca or BarrierOperation or MemoryBarrier:
                    return Access.None;
                case MethodCall call:
                    Access inside = AccessOf(call.Target, known), result = inside & Access.All;
                    if ((inside & Access.Argument) == 0) return result;
                    Access handed = Access.None;
                    foreach (var argument in call.Nodes)
                        if (argument.Type.HasFlags(TypeFlags.AddressSpaceDependent)) handed |= Behind(argument, known);
                    if ((inside & Access.ReadArgument) != 0) result |= handed & Access.Reads;
                    if ((inside & Access.WriteArgument) != 0) result |= handed & Access.Writes;
                    return result;
                case MemoryValue:
                    return Access.All;
                default:
                    return Access.None;
            }
        }

        private static Access AccessOf(Method method, Known known)
        {
            if (known.Methods.TryGetValue(method, out var access)) return access;
            if (!method.HasImplementation)
            {
                // A function of WGSL or of the emulation library: it reaches memory only through its arguments
                access = Access.None;
                foreach (var parameter in method.Parameters)
                    if (parameter.Type.HasFlags(TypeFlags.AddressSpaceDependent))
                        access = Access.All;
                return known.Methods[method] = access;
            }
            known.Methods[method] = Access.All;   // while its blocks are looked at: a function that calls itself
            access = Access.None;
            foreach (var block in method.Blocks)
                foreach (var entry in block)
                    access |= AccessOf(entry.Value, known);
            return known.Methods[method] = access;
        }

        /// <summary>The kinds of memory that <paramref name="address"/>, a pointer, a view or a structure with views, can point into.</summary>
        private static Access Behind(Value address, Known known)
        {
            address = address.Resolve();
            if (known.Addresses.TryGetValue(address, out var access)) return access;
            // The views of the parameters have no memory space of their own here (MemoryAddressSpace.Generic): look where they come from
            access = Access.None;
            var seen = new HashSet<Value>();
            var open = new Stack<Value>();
            open.Push(address);
            while (open.Count > 0)
            {
                var value = open.Pop().Resolve();
                if (!seen.Add(value)) continue;
                if (value.Type is AddressSpaceType { AddressSpace: not MemoryAddressSpace.Generic } type)
                    access |= In(type.AddressSpace);
                else if (value is Parameter parameter)
                    access |= parameter.Method == known.Kernel ? Access.Storage : Access.Argument;
                else if (value is NullValue)
                    continue;
                else if (value is MemoryValue or ControlFlowValue)
                    access |= Access.All;   // loaded from a variable, or returned by a function
                else
                {
                    bool any = false;
                    foreach (var node in value.Nodes)
                        if (node.Type.HasFlags(TypeFlags.AddressSpaceDependent))
                        {
                            open.Push(node);
                            any = true;
                        }
                    if (!any) access |= Access.All;   // made from a number
                }
            }
            return known.Addresses[address] = access;
        }

        private static Access In(MemoryAddressSpace space) => space switch
        {
            MemoryAddressSpace.Global => Access.Storage,
            MemoryAddressSpace.Shared => Access.Shared,
            MemoryAddressSpace.Local => Access.None,
            _ => Access.All,
        };
    }
}
