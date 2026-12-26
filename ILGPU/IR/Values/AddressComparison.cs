// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: AddressComparison.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Types;

namespace ILGPU.IR.Values
{
    /// <summary>
    /// Comparisons of addresses that are known when a kernel is compiled.
    /// </summary>
    /// <remarks>
    /// Backends compare addresses as numbers. Not every device gives each piece of memory
    /// numbers of its own: browsers count from the start of a buffer or an array, and CUDA
    /// and OpenCL can count from the start of the memory of a thread or a group. There, two
    /// arrays had the same address, and the first one was null.
    /// </remarks>
    static class AddressComparison
    {
        /// <summary>
        /// Returns true for null itself, whatever it is said to point to.
        /// </summary>
        public static bool IsNull(Value address)
        {
            while (true)
            {
                address = address.Resolve();
                switch (address)
                {
                    case NullValue:
                        return address.Type is PointerType;
                    case IntAsPointerCast cast:
                        return cast.Value.IsPrimitive(0);
                    case PointerCast:
                    case AddressSpaceCast:
                        address = ((CastValue)address).Value;
                        break;
                    default:
                        return false;
                }
            }
        }

        /// <summary>
        /// Returns the value an address is computed from.
        /// </summary>
        /// <param name="address">The address.</param>
        /// <param name="isElement">True, if it is an element of a view.</param>
        private static Value GetOrigin(Value address, out bool isElement)
        {
            isElement = false;
            while (true)
            {
                address = address.Resolve();
                isElement |= address.Type is ViewType;
                switch (address)
                {
                    case BaseAddressSpaceCast cast:
                        address = cast.Value;
                        break;
                    case LoadFieldAddress field:
                        address = field.Source;
                        break;
                    case LoadElementAddress element:
                        address = element.Source;
                        break;
                    case LoadArrayElementAddress element:
                        address = element.ArrayValue;
                        break;
                    case SubViewValue subView:
                        address = subView.Source;
                        break;
                    case NewView view:
                        address = view.Pointer;
                        break;
                    default:
                        return address;
                }
            }
        }

        /// <summary>
        /// Returns true for memory that a method allocates.
        /// </summary>
        private static bool IsAllocation(Value origin) =>
            origin is Alloca || origin is NewArray;

        /// <summary>
        /// Returns true for memory that a method is given.
        /// </summary>
        private static bool IsGiven(Value origin) =>
            origin is Parameter ||
            origin is GetField field && field.ObjectValue.Resolve() is Parameter;

        /// <summary>
        /// Returns true if two addresses belong to different pieces of memory.
        /// </summary>
        private static bool AreSeparate(Value left, Value right) =>
            left != right && (IsAllocation(left)
                ? IsAllocation(right) || IsGiven(right)
                : IsGiven(left) && IsAllocation(right));

        /// <summary>
        /// Compares two addresses, if they belong to different pieces of memory.
        /// </summary>
        /// <param name="left">The left address, view or array.</param>
        /// <param name="right">The right address, view or array.</param>
        /// <param name="kind">The comparison.</param>
        /// <returns>
        /// The result, or null if it is not known. Which one of two pieces of memory comes
        /// first has no meaning, but it is always the same one.
        /// </returns>
        public static bool? TryCompare(Value left, Value right, CompareKind kind)
        {
            left = GetOrigin(left, out _);
            right = GetOrigin(right, out _);
            if (!AreSeparate(left, right))
                return null;
            return kind switch
            {
                CompareKind.Equal => false,
                CompareKind.NotEqual => true,
                CompareKind.LessThan or CompareKind.LessEqual => left.Id < right.Id,
                _ => right.Id < left.Id,
            };
        }

        /// <summary>
        /// Compares an address with null, if it is known to lie in memory.
        /// </summary>
        /// <param name="address">The address, view or array.</param>
        /// <param name="kind">The comparison: address, kind, null.</param>
        /// <returns>The result, or null if it is not known.</returns>
        public static bool? TryCompareWithNull(Value address, CompareKind kind) =>
            IsAllocation(GetOrigin(address, out bool isElement)) || isElement
            ? IsTrueForMemory(kind)
            : null;

        /// <summary>
        /// Compares an address in memory with null: it is not equal, and greater.
        /// </summary>
        /// <param name="kind">The comparison: address, kind, null.</param>
        public static bool IsTrueForMemory(CompareKind kind) =>
            kind is CompareKind.NotEqual or CompareKind.GreaterThan or
                CompareKind.GreaterEqual;
    }
}
