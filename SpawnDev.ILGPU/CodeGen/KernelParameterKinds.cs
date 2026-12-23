using System;
using ILGPU;
using ILGPU.Backends.EntryPoints;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// What a kernel parameter IS, decided by its .NET type, for the WGSL, GLSL and Wasm generators.
/// </summary>
/// <remarks>
/// In the IR a user struct with one view and some ints has the same shape as an ArrayView1D/2D/3D wrapper (a view
/// pointer followed by primitive fields), so the generators' structural rules (field count, "the only pointer is the
/// first field") read `{ ArrayView&lt;byte&gt; Bytes; int A, B; }` as an ArrayView1D and `{ view; int A..E }` as an
/// ArrayView3D. The dispatchers decide by the argument's .NET type: every value type that is not an
/// <see cref="IArrayView"/> and holds views is flattened into its fields. Generators must decide the same way or the
/// layout and the bound arguments disagree (WebGPU: "layout expects 5 binding(s), but only 4 entries were built";
/// WebGL and Wasm read the wrong values; 2026-10-25, SpawnDev.Codecs SilkShellCoderTestKernel).
/// </remarks>
public static class KernelParameterKinds
{
    /// <summary>
    /// True when IR parameter <paramref name="irParameterIndex"/> of <paramref name="entryPoint"/> is a user struct:
    /// a .NET value type that is not an <see cref="IArrayView"/>. False for views, scalars, the index parameter and
    /// a capturing lambda's display class (a class), and when the type is not known.
    /// </summary>
    public static bool IsUserStruct(EntryPoint entryPoint, int irParameterIndex) =>
        ClrTypeOf(entryPoint, irParameterIndex) is { } type
        && type.IsValueType && !type.IsPrimitive && !type.IsEnum && !typeof(IArrayView).IsAssignableFrom(type);

    /// <summary>The .NET type of an IR parameter, or null for the index parameter of an implicitly grouped kernel.</summary>
    private static Type? ClrTypeOf(EntryPoint entryPoint, int irParameterIndex)
    {
        if (entryPoint == null) return null;
        int clrIndex = irParameterIndex - entryPoint.KernelIndexParameterOffset;
        if (clrIndex < 0 || clrIndex >= entryPoint.Parameters.Count) return null;
        Type type = entryPoint.Parameters[clrIndex];
        return type.IsByRef ? type.GetElementType()! : type;
    }

    /// <summary>
    /// The .NET element type of a view parameter (<c>byte</c> for an <c>ArrayView&lt;byte&gt;</c>), also of a struct that holds nothing
    /// but one view, which the IR unwraps to that view. Null for every other parameter. The IR has one type for <c>byte</c> and
    /// <c>sbyte</c> (and for the other pairs), so a generator that packs small elements takes the sign from here.
    /// </summary>
    public static Type? ViewElementType(EntryPoint entryPoint, int irParameterIndex)
    {
        if (ClrTypeOf(entryPoint, irParameterIndex) is not { } type) return null;
        if (IsUserStruct(entryPoint, irParameterIndex))
        {
            var fields = KernelArgumentFields.Describe(type);
            if (fields.Count != 1 || fields[0].Kind != KernelArgumentFieldKind.View) return null;
            type = fields[0].Type;
        }
        return typeof(IArrayView).IsAssignableFrom(type) && type.IsGenericType ? type.GetGenericArguments()[0] : null;
    }

    /// <summary>Whether <paramref name="element"/> is the unsigned type of a pair the IR has one type for.</summary>
    public static bool IsUnsignedSmallElement(Type? element) =>
        element == typeof(byte) || element == typeof(ushort) || element == typeof(QUInt4);

    /// <summary>
    /// 1, 2 or 3 when IR parameter <paramref name="irParameterIndex"/> of <paramref name="entryPoint"/> is an <c>ArrayView1D</c>,
    /// <c>ArrayView2D</c> or <c>ArrayView3D</c>, otherwise 0 (also for a plain <c>ArrayView&lt;T&gt;</c>).
    /// </summary>
    public static int ViewDimensions(EntryPoint entryPoint, int irParameterIndex)
    {
        if (ClrTypeOf(entryPoint, irParameterIndex) is not { IsGenericType: true } type) return 0;
        type = type.GetGenericTypeDefinition();
        return type == typeof(global::ILGPU.Runtime.ArrayView1D<,>) ? 1
            : type == typeof(global::ILGPU.Runtime.ArrayView2D<,>) ? 2
            : type == typeof(global::ILGPU.Runtime.ArrayView3D<,>) ? 3 : 0;
    }
}
