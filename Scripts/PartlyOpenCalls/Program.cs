// PartlyOpenCalls <assembly>...: generic method instances that Mono's AOT compiler makes for `object` although their type parameter must be a value type.
// Mono (aot-compiler.c, add_generic_instances) takes every entry of the MethodSpec table that has an open type argument and puts `object` in its place without looking at constraints.
// Entries whose arguments are ALL open are skipped later ("fully sharable"), and so are those with an open constructed type (View<T>). What is left: some open, some fixed.
// Exit code 1 when there is a fatal one. The way out: put the open type parameter on a class, Calls<T>.Run<Fixed>() instead of Calls.Run<T, Fixed>().
// Such an instance is fatal at run time only when it uses a delegate over a type that cannot exist with `object`, so the delegate types with !!n inside a value type are listed too.
using System.Collections.Immutable;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;

int fatal = 0, seen = 0;
foreach (var path in args)
{
    using var pe = new PEReader(File.OpenRead(path)); var md = pe.GetMetadataReader(); var names = new Names();
    var assembly = md.GetString(md.GetAssemblyDefinition().Name);
    for (int row = 1; row <= md.GetTableRowCount(TableIndex.MethodSpec); row++)
    {
        var spec = md.GetMethodSpecification(MetadataTokens.MethodSpecificationHandle(row));
        var arguments = spec.DecodeSignature(names, null);
        bool Open(T a) => a.Parameter; bool Constructed(T a) => !a.Parameter && a.HasParameter;
        if (!arguments.Any(Open) || arguments.All(Open) || arguments.Any(Constructed)) continue;
        if (spec.Method.Kind != HandleKind.MethodDefinition) continue;      // Mono passes over methods of other assemblies. NOT covered here: a method of a closed generic class, and what such an instance calls in turn
        var method = md.GetMethodDefinition((MethodDefinitionHandle)spec.Method);
        var parameters = method.GetGenericParameters().Select(md.GetGenericParameter).ToArray();
        var wrong = Enumerable.Range(0, arguments.Length).Where(k => arguments[k].Parameter && (parameters[k].Attributes & System.Reflection.GenericParameterAttributes.NotNullableValueTypeConstraint) != 0).ToArray();
        if (wrong.Length == 0) continue;
        seen++;
        var delegates = Delegates(md, pe, method, names, wrong);
        var type = md.GetTypeDefinition(method.GetDeclaringType());
        string name = $"{md.GetString(type.Name)}.{md.GetString(method.Name)}<{string.Join(", ", arguments.Select((a, k) => wrong.Contains(k) ? "object!" : a.Name))}>";
        if (delegates.Count > 0) fatal++;
        Console.WriteLine($"{(delegates.Count > 0 ? "FATAL " : "      ")}{assembly}: {name}{(delegates.Count > 0 ? "  uses " + string.Join("; ", delegates.Take(2)) : "")}");
    }
}
Console.WriteLine($"[report] {seen} partly open calls with a value type parameter, {fatal} of them with a delegate that cannot exist");
return fatal > 0 ? 1 : 0;

// The delegate types over a value type of one of the wrong parameters that a method's code names (only its own code, not what it calls)
static HashSet<string> Delegates(MetadataReader md, PEReader pe, MethodDefinition method, Names names, int[] wrong)
{
    var found = new HashSet<string>();
    if (method.RelativeVirtualAddress == 0) return found;
    var il = pe.GetMethodBody(method.RelativeVirtualAddress).GetILBytes()!;
    for (int at = 0; at + 4 < il.Length; at++)      // every call, callvirt and newobj, and the bytes that look like one: a token that is no member of a type is passed over
    {
        if (il[at] is not (0x28 or 0x6F or 0x73)) continue;
        int token = BitConverter.ToInt32(il, at + 1);
        if (token >> 24 != 0x0A || (token & 0xFFFFFF) == 0 || (token & 0xFFFFFF) > md.GetTableRowCount(TableIndex.MemberRef)) continue;
        var member = md.GetMemberReference((MemberReferenceHandle)MetadataTokens.EntityHandle(token));
        if (member.Parent.Kind != HandleKind.TypeSpecification) continue;
        var type = md.GetTypeSpecification((TypeSpecificationHandle)member.Parent).DecodeSignature(names, null);
        if ((type.Name.StartsWith("Action`") || type.Name.StartsWith("Func`") || md.GetString(member.Name) == "Invoke") && type.InValueType.Any(wrong.Contains)) found.Add(type.Name);
    }
    return found;
}

/// <summary>A type of a signature: its name, whether it is a method's type parameter itself, has one inside, and which ones are inside a generic value type.</summary>
record T(string Name, bool Parameter = false, bool HasParameter = false, bool ValueType = false) { public ImmutableArray<int> Direct = ImmutableArray<int>.Empty, InValueType = ImmutableArray<int>.Empty; }

sealed class Names : ISignatureTypeProvider<T, object?>
{
    static T Same(T e, string name) => new(name, false, e.HasParameter) { InValueType = e.InValueType };
    public T GetGenericInstantiation(T g, ImmutableArray<T> a) => new($"{g.Name}<{string.Join(", ", a.Select(x => x.Name))}>", false, a.Any(x => x.HasParameter), g.ValueType)
        { InValueType = a.SelectMany(x => g.ValueType ? x.Direct.Concat(x.InValueType) : x.InValueType).Distinct().ToImmutableArray() };
    public T GetGenericMethodParameter(object? c, int i) => new("!!" + i, true, true) { Direct = ImmutableArray.Create(i) };
    public T GetGenericTypeParameter(object? c, int i) => new("!" + i, true, true);
    public T GetPrimitiveType(PrimitiveTypeCode c) => new(c.ToString());
    public T GetTypeFromDefinition(MetadataReader r, TypeDefinitionHandle h, byte k) => new(r.GetString(r.GetTypeDefinition(h).Name), ValueType: k == 0x11);
    public T GetTypeFromReference(MetadataReader r, TypeReferenceHandle h, byte k) => new(r.GetString(r.GetTypeReference(h).Name), ValueType: k == 0x11);
    public T GetTypeFromSpecification(MetadataReader r, object? c, TypeSpecificationHandle h, byte k) => r.GetTypeSpecification(h).DecodeSignature(this, c);
    public T GetSZArrayType(T e) => Same(e, e.Name + "[]");
    public T GetArrayType(T e, ArrayShape s) => Same(e, e.Name + "[,]");
    public T GetByReferenceType(T e) => Same(e, e.Name + "&");
    public T GetPointerType(T e) => Same(e, e.Name + "*");
    public T GetPinnedType(T e) => e;
    public T GetModifiedType(T m, T u, bool r) => u;
    public T GetFunctionPointerType(MethodSignature<T> s) => new("fnptr");
}
