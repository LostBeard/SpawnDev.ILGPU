"""generate.py <partly-open|class|both-on-class>: writes Program.cs. 300 calls through a delegate taken from an object (as from a cache of kernels), in one of three forms:
partly-open: Calls.Call<T, K0>() from a method of T: one type argument open, one fixed. class: CallsOf<T>.Call<K0>(). both-on-class: CallsOf<T, K0>.Call().
Ten calls a method: 300 in one method overflow a buffer of the AOT compiler in the forms with a class (aot-compiler.c:11967, .NET 10.0.16)."""
import sys
form, n = sys.argv[1], 300
cls, args, call = {"partly-open": ("", "<T, K>", "Calls.Call<T, {k}>()"), "class": ("CallsOf<T>", "<K>", "CallsOf<T>.Call<{k}>()"), "both-on-class": ("CallsOf<T, K>", "", "CallsOf<T, {k}>.Call()")}[form]
on = lambda p, where: where if p else ""
class_where = {"partly-open": "", "class": " where T : unmanaged", "both-on-class": " where T : unmanaged where K : struct"}[form]
method_where = {"partly-open": " where T : unmanaged where K : struct", "class": " where K : struct", "both-on-class": ""}[form]
code = f'''static class {cls or "Calls"}{class_where}
{{
{"    public static int Count;" if not cls else ""}
    [MethodImpl(MethodImplOptions.NoInlining)] static void Done{args}(int i, View<T> v, K k){method_where} => {"Count" if not cls else "Counter.Count"} += i;
    [MethodImpl(MethodImplOptions.NoInlining)] static object Load{args}(){method_where} => (Action<int, View<T>, K>)Done{args};
    [MethodImpl(MethodImplOptions.NoInlining)] public static void Call{args}(){method_where}
    {{
        object kernel = Load{args}();
        ((Action<int, View<T>, K>)kernel)(1, default, default);
    }}
}}'''
count = "Counter.Count" if cls else "Calls.Count"
nl = "\n"
print(f'''using System;
using System.Runtime.CompilerServices;

struct View<T> where T : unmanaged {{ public int Length; public long Offset; }}
{nl.join(f"struct K{i} {{ public int Value; }}" for i in range(n))}
{"static class Counter { public static int Count; }" if cls else ""}
{code}

static class Program
{{
{nl.join(f"    static void Ten{t}<T>() where T : unmanaged {{ " + " ".join(call.replace("{k}", f"K{i}") + ";" for i in range(t * 10, t * 10 + 10)) + " }" for t in range(n // 10))}
    static void All<T>() where T : unmanaged {{ {" ".join(f"Ten{t}<T>();" for t in range(n // 10))} }}

    static int Main()
    {{
        Console.WriteLine($"[report] .NET {{Environment.Version}}, {form}: start");
        All<int>(); All<float>(); All<long>();
        Console.WriteLine($"[report] {form}: done, {{{count}}} of {3 * n} calls");
        return 0;
    }}
}}''', file=open("Program.cs", "w", newline="\n"))
