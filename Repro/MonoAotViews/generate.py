"""generate.py <partly-open|class>: writes Program.cs. 300 calls in one of two forms, everything else is the same."""
import sys
form, n = sys.argv[1], 300
head = '''using System;
using System.Runtime.CompilerServices;

struct View<T> where T : unmanaged { public int Length; public long Offset; }
''' + "\n".join(f"struct K{i} {{ }}" for i in range(n))
body = '''        Action<int, View<T>, K> d = Done;
        d(1, default, default);'''
if form == "partly-open":
    calls = "\n".join(f"        Calls.Call<T, K{i}>();" for i in range(n))
    code = f'''
static class Calls
{{
    public static int Count;
    [MethodImpl(MethodImplOptions.NoInlining)] static void Done<T, K>(int i, View<T> v, K k) where T : unmanaged where K : struct => Count += i;
    [MethodImpl(MethodImplOptions.NoInlining)] public static void Call<T, K>() where T : unmanaged where K : struct
    {{
{body.replace("Done;", "Done<T, K>;")}
    }}
}}'''
else:
    calls = "\n".join(f"        Calls<T>.Call<K{i}>();" for i in range(n))
    code = f'''
static class Calls {{ public static int Count; }}
static class Calls<T> where T : unmanaged
{{
    [MethodImpl(MethodImplOptions.NoInlining)] static void Done<K>(int i, View<T> v, K k) where K : struct => Calls.Count += i;
    [MethodImpl(MethodImplOptions.NoInlining)] public static void Call<K>() where K : struct
    {{
{body.replace("Done;", "Done<K>;")}
    }}
}}'''
print(head + code + f'''

static class Program
{{
    static void All<T>() where T : unmanaged
    {{
{calls}
    }}

    static int Main()
    {{
        Console.WriteLine($"[report] .NET {{Environment.Version}}, {form}: start");
        All<int>(); All<float>(); All<long>();
        Console.WriteLine($"[report] {form}: done, {{Calls.Count}} of {3 * n} calls");
        return 0;
    }}
}}''', file=open("Program.cs", "w", newline="\n"))
