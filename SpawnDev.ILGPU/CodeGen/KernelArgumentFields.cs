using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Backends.EntryPoints;
using ILGPU.IR.Types;
using ILGPU.Runtime;
using ILGPU.Util;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>What one field of a flattened kernel argument is.</summary>
public enum KernelArgumentFieldKind
{
    /// <summary>A view: a buffer binding.</summary>
    View,
    /// <summary>The length of the view in <see cref="KernelArgumentField.ViewField"/>, which every backend passes with the view.</summary>
    ViewLength,
    /// <summary>A number: a field of the struct, or an extent or stride of a view that has more of them than its length.</summary>
    Value,
    /// <summary>A field without a value (an empty struct such as <c>Stride1D.Dense</c>, or the filler of a struct with a fixed size).</summary>
    Padding,
}

/// <summary>One field of a flattened kernel argument (<see cref="KernelArgumentFields"/>).</summary>
/// <param name="Name">The dotted name in the argument (<c>Tables.PulsesAt</c>); empty for the argument itself.</param>
/// <param name="Kind">What the field is.</param>
/// <param name="Type">The .NET type of the field (an enum's underlying type).</param>
/// <param name="ViewField">For <see cref="KernelArgumentFieldKind.ViewLength"/>: the position of the view; otherwise -1.</param>
public sealed record KernelArgumentField(string Name, KernelArgumentFieldKind Kind, Type Type, int ViewField = -1);

/// <summary>
/// The fields of a kernel argument that holds views, one entry for every field the argument has in the IR and in the same order.
/// </summary>
/// <remarks>
/// The IR replaces a struct by its fields, recursively, and an <c>ArrayView1D/2D/3D</c> is such a struct too: its pointer, its
/// extents, the fields of its stride. The generators see only that flat list, and the launch code has the .NET value. Both used to
/// find their way with rules of their own (count the fields, skip an <c>Int64</c> behind a view, match the n-th number with the n-th
/// number), which agreed for a plain view and a few ints and not beyond: a 2D view in a struct, a <c>long</c> behind a view, an
/// <c>Index2D</c>, a strided 1D view. This is the one list both sides use, made from ILGPU's own type information
/// (<see cref="TypeInformationManager"/>), which also makes the IR types.
/// </remarks>
[UnconditionalSuppressMessage("Trimming", "IL2070", Justification = TrimmingAnnotations.StructureLayout)]
[UnconditionalSuppressMessage("Trimming", "IL2075", Justification = TrimmingAnnotations.StructureLayout)]
public static class KernelArgumentFields
{
    /// <summary>The fields of an argument of type <paramref name="type"/>, in IR order.</summary>
    public static IReadOnlyList<KernelArgumentField> Describe(Type type) => NodeOf(type).Fields;

    /// <summary>
    /// The fields of IR parameter <paramref name="irParameterIndex"/>, or null for the index parameter and for a parameter whose type is
    /// not a struct (a plain <c>ArrayView&lt;T&gt;</c>, a number). The captures of a lambda are a struct in the IR.
    /// </summary>
    public static IReadOnlyList<KernelArgumentField>? OfParameter(EntryPoint entryPoint, int irParameterIndex)
    {
        int index = irParameterIndex - entryPoint.KernelIndexParameterOffset;
        if (index < 0 || index >= entryPoint.Parameters.Count) return null;
        Type type = entryPoint.Parameters[index];
        if (type.IsByRef) type = type.GetElementType()!;
        return (type.IsValueType || HoldsCaptures(type)) && BasicTypeOf(type) == BasicValueType.None && !type.IsArrayViewType(out _) ? Describe(type) : null;
    }

    /// <summary>
    /// Whether an <c>ArrayView1D/2D/3D</c> type has numbers besides its length (every one except a dense 1D view): a launch then passes
    /// them like the numbers of a struct wherever the kernel reads the view as one.
    /// </summary>
    public static bool HasShapeValues(Type viewType)
    {
        foreach (var field in Describe(viewType))
            if (field.Kind == KernelArgumentFieldKind.Value) return true;
        return false;
    }

    /// <summary>
    /// Adds the values of <paramref name="argument"/>'s fields to <paramref name="values"/>, one for each entry of
    /// <see cref="Describe"/>. A view length and a padding field add null: nothing passes them as a number.
    /// </summary>
    public static void AddValues(object argument, List<object?> values) => NodeOf(argument.GetType()).AddValues(argument, values);

    /// <summary>Whether an argument of type <paramref name="type"/> is or holds a view.</summary>
    public static bool HoldsViews(Type type) => NodeOf(type).HoldsViews;

    /// <summary>
    /// The view of a struct with no other field, which the IR unwraps to that view (the kernel then has a view parameter, not a struct);
    /// null for every other argument.
    /// </summary>
    public static IArrayView? SingleView(object? argument)
    {
        if (argument?.GetType() is not { IsValueType: true, IsPrimitive: false, IsEnum: false } type) return null;
        var node = NodeOf(type);
        if (node.Fields.Length != 1 || !node.HoldsViews) return null;
        var values = new List<object?>(1);
        node.AddValues(argument, values);
        return values[0] as IArrayView;
    }

    /// <summary>
    /// The number of a struct (or of a lambda's captures) with no other field, which the IR unwraps to that number (the kernel then has
    /// a scalar parameter, not a struct); every other argument unchanged.
    /// </summary>
    public static object? UnwrapNumber(object? argument)
    {
        if (argument == null) return null;
        var type = argument.GetType();
        if (type.IsPrimitive || type.IsEnum || !(type.IsValueType || HoldsCaptures(type)) || BasicTypeOf(type) != BasicValueType.None) return argument;
        var node = NodeOf(type);
        if (node.Fields.Length != 1 || node.Fields[0].Kind != KernelArgumentFieldKind.Value) return argument;
        var values = new List<object?>(1);
        node.AddValues(argument, values);
        return values[0];
    }

    /// <summary>The class a capturing lambda keeps its variables in.</summary>
    public static bool HoldsCaptures(Type type) => type.IsClass && type.IsDefined(typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false);

    /// <summary>
    /// The number of elements of a fixed buffer or an inline array: .NET shows one field, the first element, and forbids <c>Equals</c> and
    /// <c>GetHashCode</c> on an inline array. 1 for every other type.
    /// </summary>
    internal static int NumElementsOf(Type type) => s_numElements.GetOrAdd(type, static t =>
        t is { IsValueType: true, IsPrimitive: false, IsEnum: false } &&
        t.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic) is [{ FieldType.IsValueType: true }]
            ? s_types.GetTypeInfo(t).NumElements : 1);

    /// <summary>An element of a value for whose type <see cref="NumElementsOf"/> gives more than 1.</summary>
    internal static object GetElement(object value, int index) => s_types.GetTypeInfo(value.GetType()).GetElement(value, index);

    /// <summary>Whether a struct without views is or holds a fixed buffer or an inline array.</summary>
    internal static bool HoldsArrays(Type type) => NodeOf(type).HoldsArrays;

    private static readonly ConcurrentDictionary<Type, int> s_numElements = new();

    /// <summary>The alignment of a field of type <paramref name="type"/> in a struct of the IR.</summary>
    internal static int AlignmentOf(Type type) => NaturalLayout(type).Alignment;

    private static readonly ConcurrentDictionary<Type, Node> s_nodes = new();
    private static readonly TypeInformationManager s_types = new();

    private static Node NodeOf(Type type) => s_nodes.TryGetValue(type, out var node) ? node : s_nodes.GetOrAdd(type, new Node(type));

    private static BasicValueType BasicTypeOf(Type type) =>
        (type.IsEnum ? type.GetEnumUnderlyingType() : type).GetBasicValueType();

    private static bool IsDenseView(Type type) =>
        type.IsGenericType && type.GetGenericTypeDefinition() == typeof(ArrayView1D<,>) && type.GetGenericArguments()[1] == typeof(Stride1D.Dense);

    /// <summary>A type of the argument's tree: a view, a number, or a struct with the nodes of its fields.</summary>
    private sealed class Node
    {
        internal readonly KernelArgumentField[] Fields;
        internal bool HoldsViews => _holdsViews ??= Array.Exists(Fields, f => f.Kind == KernelArgumentFieldKind.View);
        private bool? _holdsViews;
        internal bool HoldsArrays => _array != null || Array.Exists(_structNodes, n => n.HoldsArrays);
        private readonly FieldInfo[] _structFields = Array.Empty<FieldInfo>();
        private readonly Node[] _structNodes = Array.Empty<Node>();
        private readonly Type? _enumType;
        private readonly int _fillers;                  // fields behind the struct's own, for its fixed size
        private readonly Type? _fixedElement;           // the type of the fillers behind a single field, null for bytes
        private readonly TypeInformationManager.TypeInformation? _array;    // a fixed buffer or an inline array

        internal Node(Type type)
        {
            if (BasicTypeOf(type) != BasicValueType.None || type.IsPointer || type == typeof(IntPtr) || type == typeof(UIntPtr))
            {
                if (type.IsEnum) _enumType = type.GetEnumUnderlyingType();
                Fields = new[] { new KernelArgumentField(string.Empty, KernelArgumentFieldKind.Value, _enumType ?? type) };
                return;
            }
            if (type.IsArrayViewType(out _))
            {
                Fields = new[] { new KernelArgumentField(string.Empty, KernelArgumentFieldKind.View, type) };
                return;
            }
            if (IsDenseView(type))
            {
                // the view itself stands for its pointer: its length is its extent, which its base view may exceed
                Fields = new[]
                {
                    new KernelArgumentField(string.Empty, KernelArgumentFieldKind.View, type),
                    new KernelArgumentField(nameof(ArrayView1D<int, Stride1D.Dense>.Extent), KernelArgumentFieldKind.ViewLength, typeof(long), 0),
                    new KernelArgumentField(nameof(ArrayView1D<int, Stride1D.Dense>.Stride), KernelArgumentFieldKind.Padding, typeof(byte)),
                };
                return;
            }

            var info = s_types.GetTypeInfo(type);
            var fields = new List<KernelArgumentField>();
            _structFields = new FieldInfo[info.NumFields];
            _structNodes = new Node[info.NumFields];
            bool holdsViews = false;
            for (int i = 0; i < info.NumFields; i++)
            {
                var field = _structFields[i] = info.Fields[i];
                var node = _structNodes[i] = NodeOf(field.FieldType);
                int start = fields.Count;
                string name = FieldName(field);
                foreach (var f in node.Fields)
                {
                    holdsViews |= f.Kind == KernelArgumentFieldKind.View;
                    fields.Add(f with
                    {
                        Name = f.Name.Length == 0 ? name : name + "." + f.Name,
                        ViewField = f.ViewField < 0 ? -1 : f.ViewField + start,
                    });
                }
            }
            if (info.NumElements > 1)
            {
                _array = info;
                var element = _structNodes[0].Fields;
                fields.Clear();
                for (int i = 0; i < info.NumElements; i++)
                    foreach (var f in element) fields.Add(f with { Name = f.Name.Length == 0 ? $"[{i}]" : $"[{i}].{f.Name}" });
            }
            else if (fields.Count == 0)
                fields.Add(new KernelArgumentField(string.Empty, KernelArgumentFieldKind.Padding, typeof(byte)));
            else if (info.Size > 0 && !holdsViews)
            {
                // StructureType.Builder.Seal: a struct with a fixed size is filled up, one with a single field (a fixed buffer) in the
                // size of that field
                int missing = info.Size - NaturalLayout(type).Size;
                if (missing > 0)
                {
                    if (fields.Count == 1 && fields[0].Kind == KernelArgumentFieldKind.Value)
                    {
                        _fixedElement = fields[0].Type;
                        _fillers = missing / NaturalLayout(_fixedElement).Size;
                    }
                    else _fillers = missing;
                    for (int i = 0; i < _fillers; i++)
                        fields.Add(_fixedElement != null
                            ? fields[0] with { Name = $"[{i + 1}]" }
                            : new KernelArgumentField(string.Empty, KernelArgumentFieldKind.Padding, typeof(byte)));
                }
            }
            Fields = fields.ToArray();
        }

        internal void AddValues(object? value, List<object?> values)
        {
            if (Fields[0].Name.Length == 0 && _structFields.Length == 0)
            {
                values.Add(Fields[0].Kind == KernelArgumentFieldKind.Padding ? null
                    : _enumType != null && value != null ? Convert.ChangeType(value, _enumType) : value);
                for (int i = 1; i < Fields.Length; i++) values.Add(null);   // a dense view's length and stride
                return;
            }
            if (_array != null)
            {
                for (int i = 0; i < _array.NumElements; i++) _structNodes[0].AddValues(value == null ? null : _array.GetElement(value, i), values);
                return;
            }
            for (int i = 0; i < _structFields.Length; i++)
                _structNodes[i].AddValues(value == null ? null : _structFields[i].GetValue(value), values);
            if (_structFields.Length == 0) values.Add(null);
            for (int i = 1; i <= _fillers; i++)
                values.Add(_fixedElement != null && value != null ? FixedElement(value, _fixedElement, i) : null);
        }
    }

    /// <summary>A property's name for its compiler-made field.</summary>
    private static string FieldName(FieldInfo field) =>
        field.Name.Length > 0 && field.Name[0] == '<' && field.Name.IndexOf('>') is var end && end > 1 ? field.Name.Substring(1, end - 1) : field.Name;

    /// <summary>Size and alignment without a fixed size of <paramref name="type"/> itself, as StructureType.Builder adds the fields up.</summary>
    private static (int Size, int Alignment) NaturalLayout(Type type)
    {
        if (BasicTypeOf(type) != BasicValueType.None)
        {
            int size = BasicTypeOf(type) == BasicValueType.Int1 ? 1 : Interop.SizeOf(type.IsEnum ? type.GetEnumUnderlyingType() : type);
            return (size, size);
        }
        int offset = 0, alignment = 1;
        foreach (var fieldType in s_types.GetTypeInfo(type).FieldTypes)
        {
            var (size, align) = NaturalLayout(fieldType);
            if (BasicTypeOf(fieldType) == BasicValueType.None) size = Math.Max(size, s_types.GetTypeInfo(fieldType).Size);
            offset = (offset + align - 1) / align * align + size;
            alignment = Math.Max(alignment, align);
        }
        offset *= s_types.GetTypeInfo(type).NumElements;
        return ((offset + alignment - 1) / alignment * alignment, alignment);
    }

    private static object FixedElement(object fixedBuffer, Type element, int index)
    {
        var pin = GCHandle.Alloc(fixedBuffer, GCHandleType.Pinned);
        try
        {
            IntPtr at = pin.AddrOfPinnedObject() + index * NaturalLayout(element).Size;
            return element == typeof(bool) ? Marshal.ReadByte(at) != 0 : element == typeof(char) ? (char)Marshal.ReadInt16(at) : Marshal.PtrToStructure(at, element)!;
        }
        finally
        {
            pin.Free();
        }
    }
}
