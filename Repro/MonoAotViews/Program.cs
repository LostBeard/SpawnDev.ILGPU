// Which code makes the AOT compiler write a delegate-invoke wrapper for a View<T> of the shared reference type, although T : unmanaged rules reference types out?
// Each way has a marker type of its own, so the names of the compiled functions tell which one did it.
using System;
using System.Runtime.CompilerServices;

struct View<T> where T : unmanaged { public int Length; public long Offset; }
struct MarkOne { } struct MarkTwo { } struct MarkMixed { } struct MarkClosure { } struct MarkAsync { } struct MarkInstance { } struct MarkGenericClass { } struct MarkCreated { } struct MarkUncalled { }
interface IOrder { } struct OrderA : IOrder { } struct OrderB : IOrder { }

static class Ways
{
    public static int Calls;
    [MethodImpl(MethodImplOptions.NoInlining)] static void Done<T, TMark>(int i, View<T> v, TMark m) where T : unmanaged => Calls += i;

    // every type parameter is a value type
    [MethodImpl(MethodImplOptions.NoInlining)] public static void One<T>(object d) where T : unmanaged => ((Action<int, View<T>, MarkOne>)d)(1, default, default);
    [MethodImpl(MethodImplOptions.NoInlining)] public static void Two<T, TOrder>(object d) where T : unmanaged where TOrder : struct, IOrder => ((Action<int, View<T>, MarkTwo>)d)(1, default, default);
    // one is not
    [MethodImpl(MethodImplOptions.NoInlining)] public static void Mixed<T, TAny>(object d) where T : unmanaged => ((Action<int, View<T>, MarkMixed>)d)(1, default, default);
    // the call is in a closure's class
    [MethodImpl(MethodImplOptions.NoInlining)] public static Action Closure<T>(object d) where T : unmanaged { var typed = (Action<int, View<T>, MarkClosure>)d; return () => typed(1, default, default); }
    [MethodImpl(MethodImplOptions.NoInlining)] public static void Created<T>() where T : unmanaged { Action<int, View<T>, MarkCreated> d = Done<T, MarkCreated>; d(1, default, default); }
    // compiled, never called
    [MethodImpl(MethodImplOptions.NoInlining)] public static void Uncalled<T>(object d) where T : unmanaged => ((Action<int, View<T>, MarkUncalled>)d)(1, default, default);

    public static object Make<T, TMark>() where T : unmanaged => (Action<int, View<T>, TMark>)Done<T, TMark>;
}

sealed class Instance
{
    [MethodImpl(MethodImplOptions.NoInlining)] public void Call<T, TOrder>(object d) where T : unmanaged where TOrder : struct, IOrder => ((Action<int, View<T>, MarkInstance>)d)(1, default, default);
}

sealed class GenericClass<T> where T : unmanaged
{
    [MethodImpl(MethodImplOptions.NoInlining)] public void Call(object d) => ((Action<int, View<T>, MarkGenericClass>)d)(1, default, default);
}

static class Program
{
    static void All<T>() where T : unmanaged
    {
        Ways.One<T>(Ways.Make<T, MarkOne>());
        Ways.Two<T, OrderA>(Ways.Make<T, MarkTwo>()); Ways.Two<T, OrderB>(Ways.Make<T, MarkTwo>());
        Ways.Mixed<T, string>(Ways.Make<T, MarkMixed>());
        Ways.Closure<T>(Ways.Make<T, MarkClosure>())();
        Ways.Created<T>();
        new Instance().Call<T, OrderA>(Ways.Make<T, MarkInstance>());
        new GenericClass<T>().Call(Ways.Make<T, MarkGenericClass>());
    }

    static int Main(string[] args)
    {
        if (args.Length > 100) Ways.Uncalled<int>(new object());
        All<int>(); All<float>(); All<Half>(); All<long>();
        Console.WriteLine($"[report] {Ways.Calls} calls, .NET {Environment.Version}");
        return 0;
    }
}
