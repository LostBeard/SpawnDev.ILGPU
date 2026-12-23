using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // An address chosen at run time: `ref var e = ref (c ? ref items[i] : ref items[j]);`, or `e = ref items[k];` in a loop. WGSL and
    // GLSL have no pointer variables: the shader did not compile on WebGPU, and on WebGL the kernel read the element's INDEX as its
    // value. Within one view the index is chosen now (ChooseElementIndices); other addresses are refused there.
    public abstract partial class BackendTestBase
    {
        private const int ChosenAddressCount = 256;

        private static void ChosenAddressReadIntKernel(Index1D i, ArrayView<int> items, ArrayView<int> o)
        {
            ref int e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items.SubView(40, ChosenAddressCount)[i ^ 1];
            o[i] = e + 1;
        }

        private static void ChosenAddressLoopIntKernel(Index1D i, ArrayView<int> items, ArrayView<int> o)
        {
            ref int e = ref items[i];
            int sum = default;
            for (int k = 0; k < (i & 3) + 1; k++)
            {
                if ((FieldAddressWork(i + k) & 1) != 0) e = ref items[i + k * 7];
                sum = sum + e;
            }
            o[i] = sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ChosenAddressFunctionInt(ArrayView<int> items, int i)
        {
            ref int e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items[i + 40];
            return e + FieldAddressWork(i + 1);
        }

        private static void ChosenAddressFunctionIntKernel(Index1D i, ArrayView<int> items, ArrayView<int> o) => o[i] = ChosenAddressFunctionInt(items, i);

        // writes one of two elements that belong to this thread
        private static void ChosenAddressStoreIntKernel(Index1D i, ArrayView<int> items, ArrayView<int> o)
        {
            ref int e = ref (FieldAddressWork(i) & 1) == 0 ? ref o[i] : ref o[i + ChosenAddressCount];
            e = e + FieldAddressWork(i);
        }

        private static void ChosenAddressReadLongKernel(Index1D i, ArrayView<long> items, ArrayView<long> o)
        {
            ref long e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items.SubView(40, ChosenAddressCount)[i ^ 1];
            o[i] = e + 1 * 0x100000001L;
        }

        private static void ChosenAddressLoopLongKernel(Index1D i, ArrayView<long> items, ArrayView<long> o)
        {
            ref long e = ref items[i];
            long sum = default;
            for (int k = 0; k < (i & 3) + 1; k++)
            {
                if ((FieldAddressWork(i + k) & 1) != 0) e = ref items[i + k * 7];
                sum = sum + e;
            }
            o[i] = sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static long ChosenAddressFunctionLong(ArrayView<long> items, int i)
        {
            ref long e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items[i + 40];
            return e + FieldAddressWork(i + 1) * 0x100000001L;
        }

        private static void ChosenAddressFunctionLongKernel(Index1D i, ArrayView<long> items, ArrayView<long> o) => o[i] = ChosenAddressFunctionLong(items, i);

        // writes one of two elements that belong to this thread
        private static void ChosenAddressStoreLongKernel(Index1D i, ArrayView<long> items, ArrayView<long> o)
        {
            ref long e = ref (FieldAddressWork(i) & 1) == 0 ? ref o[i] : ref o[i + ChosenAddressCount];
            e = e + FieldAddressWork(i) * 0x100000001L;
        }

        private static void ChosenAddressReadDoubleKernel(Index1D i, ArrayView<double> items, ArrayView<double> o)
        {
            ref double e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items.SubView(40, ChosenAddressCount)[i ^ 1];
            o[i] = e + (1 & 1023);
        }

        private static void ChosenAddressLoopDoubleKernel(Index1D i, ArrayView<double> items, ArrayView<double> o)
        {
            ref double e = ref items[i];
            double sum = default;
            for (int k = 0; k < (i & 3) + 1; k++)
            {
                if ((FieldAddressWork(i + k) & 1) != 0) e = ref items[i + k * 7];
                sum = sum + e;
            }
            o[i] = sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static double ChosenAddressFunctionDouble(ArrayView<double> items, int i)
        {
            ref double e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items[i + 40];
            return e + (FieldAddressWork(i + 1) & 1023);
        }

        private static void ChosenAddressFunctionDoubleKernel(Index1D i, ArrayView<double> items, ArrayView<double> o) => o[i] = ChosenAddressFunctionDouble(items, i);

        // writes one of two elements that belong to this thread
        private static void ChosenAddressStoreDoubleKernel(Index1D i, ArrayView<double> items, ArrayView<double> o)
        {
            ref double e = ref (FieldAddressWork(i) & 1) == 0 ? ref o[i] : ref o[i + ChosenAddressCount];
            e = e + (FieldAddressWork(i) & 1023);
        }

        private static void ChosenAddressReadFloatKernel(Index1D i, ArrayView<float> items, ArrayView<float> o)
        {
            ref float e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items.SubView(40, ChosenAddressCount)[i ^ 1];
            o[i] = e + (1 & 1023);
        }

        private static void ChosenAddressLoopFloatKernel(Index1D i, ArrayView<float> items, ArrayView<float> o)
        {
            ref float e = ref items[i];
            float sum = default;
            for (int k = 0; k < (i & 3) + 1; k++)
            {
                if ((FieldAddressWork(i + k) & 1) != 0) e = ref items[i + k * 7];
                sum = sum + e;
            }
            o[i] = sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static float ChosenAddressFunctionFloat(ArrayView<float> items, int i)
        {
            ref float e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items[i + 40];
            return e + (FieldAddressWork(i + 1) & 1023);
        }

        private static void ChosenAddressFunctionFloatKernel(Index1D i, ArrayView<float> items, ArrayView<float> o) => o[i] = ChosenAddressFunctionFloat(items, i);

        // writes one of two elements that belong to this thread
        private static void ChosenAddressStoreFloatKernel(Index1D i, ArrayView<float> items, ArrayView<float> o)
        {
            ref float e = ref (FieldAddressWork(i) & 1) == 0 ? ref o[i] : ref o[i + ChosenAddressCount];
            e = e + (FieldAddressWork(i) & 1023);
        }

        private static void ChosenAddressReadByteKernel(Index1D i, ArrayView<byte> items, ArrayView<byte> o)
        {
            ref byte e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items.SubView(40, ChosenAddressCount)[i ^ 1];
            o[i] = (byte)(e + 1);
        }

        private static void ChosenAddressLoopByteKernel(Index1D i, ArrayView<byte> items, ArrayView<byte> o)
        {
            ref byte e = ref items[i];
            byte sum = default;
            for (int k = 0; k < (i & 3) + 1; k++)
            {
                if ((FieldAddressWork(i + k) & 1) != 0) e = ref items[i + k * 7];
                sum = (byte)(sum + e);
            }
            o[i] = sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static byte ChosenAddressFunctionByte(ArrayView<byte> items, int i)
        {
            ref byte e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items[i + 40];
            return (byte)(e + FieldAddressWork(i + 1));
        }

        private static void ChosenAddressFunctionByteKernel(Index1D i, ArrayView<byte> items, ArrayView<byte> o) => o[i] = ChosenAddressFunctionByte(items, i);

        // writes one of two elements that belong to this thread
        private static void ChosenAddressStoreByteKernel(Index1D i, ArrayView<byte> items, ArrayView<byte> o)
        {
            ref byte e = ref (FieldAddressWork(i) & 1) == 0 ? ref o[i] : ref o[i + ChosenAddressCount];
            e = (byte)(e + FieldAddressWork(i));
        }

        private static void ChosenAddressReadShortKernel(Index1D i, ArrayView<short> items, ArrayView<short> o)
        {
            ref short e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items.SubView(40, ChosenAddressCount)[i ^ 1];
            o[i] = (short)(e + 1);
        }

        private static void ChosenAddressLoopShortKernel(Index1D i, ArrayView<short> items, ArrayView<short> o)
        {
            ref short e = ref items[i];
            short sum = default;
            for (int k = 0; k < (i & 3) + 1; k++)
            {
                if ((FieldAddressWork(i + k) & 1) != 0) e = ref items[i + k * 7];
                sum = (short)(sum + e);
            }
            o[i] = sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static short ChosenAddressFunctionShort(ArrayView<short> items, int i)
        {
            ref short e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items[i + 40];
            return (short)(e + FieldAddressWork(i + 1));
        }

        private static void ChosenAddressFunctionShortKernel(Index1D i, ArrayView<short> items, ArrayView<short> o) => o[i] = ChosenAddressFunctionShort(items, i);

        // writes one of two elements that belong to this thread
        private static void ChosenAddressStoreShortKernel(Index1D i, ArrayView<short> items, ArrayView<short> o)
        {
            ref short e = ref (FieldAddressWork(i) & 1) == 0 ? ref o[i] : ref o[i + ChosenAddressCount];
            e = (short)(e + FieldAddressWork(i));
        }

        private static void ChosenAddressReadHalfKernel(Index1D i, ArrayView<Half> items, ArrayView<Half> o)
        {
            ref Half e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items.SubView(40, ChosenAddressCount)[i ^ 1];
            o[i] = (Half)((float)e + (1 & 3));
        }

        private static void ChosenAddressLoopHalfKernel(Index1D i, ArrayView<Half> items, ArrayView<Half> o)
        {
            ref Half e = ref items[i];
            Half sum = default;
            for (int k = 0; k < (i & 3) + 1; k++)
            {
                if ((FieldAddressWork(i + k) & 1) != 0) e = ref items[i + k * 7];
                sum = (Half)((float)sum + (float)e);
            }
            o[i] = sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static Half ChosenAddressFunctionHalf(ArrayView<Half> items, int i)
        {
            ref Half e = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i] : ref items[i + 40];
            return (Half)((float)e + (FieldAddressWork(i + 1) & 3));
        }

        private static void ChosenAddressFunctionHalfKernel(Index1D i, ArrayView<Half> items, ArrayView<Half> o) => o[i] = ChosenAddressFunctionHalf(items, i);

        // writes one of two elements that belong to this thread
        private static void ChosenAddressStoreHalfKernel(Index1D i, ArrayView<Half> items, ArrayView<Half> o)
        {
            ref Half e = ref (FieldAddressWork(i) & 1) == 0 ? ref o[i] : ref o[i + ChosenAddressCount];
            e = (Half)((float)e + (FieldAddressWork(i) & 3));
        }

        // the same field of two elements, and elements of an array of the kernel
        private static void ChosenAddressFieldKernel(Index1D i, ArrayView<FieldAddressItem> items, ArrayView<long> o)
        {
            ref long q = ref (FieldAddressWork(i) & 1) == 0 ? ref items[i].In.Q : ref items[i ^ 1].In.Q;
            var own = new int[8];
            for (int k = 0; k < 8; k++) own[k] = i * k;
            ref int e = ref (i & 2) == 0 ? ref own[i & 7] : ref own[(i + 3) & 7];
            e += 1000;
            o[i] = q * 3 + own[i & 7] - own[(i + 3) & 7] * 5;
        }

        private static void ChosenAddressBuffersKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> o)
        {
            ref int e = ref (FieldAddressWork(i) & 1) == 0 ? ref a[i] : ref b[i];
            o[i] = e + 1;
        }

        private static void ChosenAddressLocalsKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> o)
        {
            int x = a[i], y = b[i];
            ref int e = ref (FieldAddressWork(i) & 1) == 0 ? ref x : ref y;
            e += 1000;
            o[i] = x * 3 + y;
        }

        private async Task ChosenAddressCheck<T>(Accelerator accelerator, Action<Index1D, ArrayView<T>, ArrayView<T>> kernel, Func<int, T> value, Action<T[], T[], int> expected)
            where T : unmanaged, IEquatable<T>
        {
            const int N = ChosenAddressCount;
            var items = Enumerable.Range(0, N + 40).Select(value).ToArray();
            var o = Enumerable.Range(7, 2 * N).Select(value).ToArray();
            using var input = accelerator.Allocate1D(items);
            using var output = accelerator.Allocate1D(o);
            accelerator.LoadAutoGroupedStreamKernel(kernel)(N, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<T>();
            for (int i = 0; i < N; i++) expected(items, o, i);
            for (int i = 0; i < o.Length; i++)
            {
                if (!got[i].Equals(o[i]))
                    throw new Exception($"{typeof(T).Name}: o[{i}] = {got[i]}, expected {o[i]}");
            }
        }

        [TestMethod]
        public async Task ChosenAddress_OfAnElement() => await RunTest(async accelerator =>
        {
            await ChosenAddressCheck<int>(accelerator, ChosenAddressReadIntKernel, i => i * 3, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : 40 + (i ^ 1)];
                o[i] = e + 1;
            });
            await ChosenAddressCheck<long>(accelerator, ChosenAddressReadLongKernel, i => i * 0x700000001L, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : 40 + (i ^ 1)];
                o[i] = e + 1 * 0x100000001L;
            });
            await ChosenAddressCheck<double>(accelerator, ChosenAddressReadDoubleKernel, i => i * 0.25, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : 40 + (i ^ 1)];
                o[i] = e + (1 & 1023);
            });
            await ChosenAddressCheck<float>(accelerator, ChosenAddressReadFloatKernel, i => i * 0.5f, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : 40 + (i ^ 1)];
                o[i] = e + (1 & 1023);
            });
            await ChosenAddressCheck<byte>(accelerator, ChosenAddressReadByteKernel, i => (byte)(i * 5), (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : 40 + (i ^ 1)];
                o[i] = (byte)(e + 1);
            });
            await ChosenAddressCheck<short>(accelerator, ChosenAddressReadShortKernel, i => (short)(i * 321), (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : 40 + (i ^ 1)];
                o[i] = (short)(e + 1);
            });
            await ChosenAddressCheck<Half>(accelerator, ChosenAddressReadHalfKernel, i => (Half)(float)(i & 31), (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : 40 + (i ^ 1)];
                o[i] = (Half)((float)e + (1 & 3));
            });
        });

        [TestMethod]
        public async Task ChosenAddress_ReassignedInALoop() => await RunTest(async accelerator =>
        {
            await ChosenAddressCheck<int>(accelerator, ChosenAddressLoopIntKernel, i => i * 3, (items, o, i) =>
            {
                var (at, sum) = (i, default(int));
                for (int k = 0; k < (i & 3) + 1; k++)
                {
                    if ((FieldAddressWork(i + k) & 1) != 0) at = i + k * 7;
                    sum = sum + items[at];
                }
                o[i] = sum;
            });
            await ChosenAddressCheck<long>(accelerator, ChosenAddressLoopLongKernel, i => i * 0x700000001L, (items, o, i) =>
            {
                var (at, sum) = (i, default(long));
                for (int k = 0; k < (i & 3) + 1; k++)
                {
                    if ((FieldAddressWork(i + k) & 1) != 0) at = i + k * 7;
                    sum = sum + items[at];
                }
                o[i] = sum;
            });
            await ChosenAddressCheck<double>(accelerator, ChosenAddressLoopDoubleKernel, i => i * 0.25, (items, o, i) =>
            {
                var (at, sum) = (i, default(double));
                for (int k = 0; k < (i & 3) + 1; k++)
                {
                    if ((FieldAddressWork(i + k) & 1) != 0) at = i + k * 7;
                    sum = sum + items[at];
                }
                o[i] = sum;
            });
            await ChosenAddressCheck<float>(accelerator, ChosenAddressLoopFloatKernel, i => i * 0.5f, (items, o, i) =>
            {
                var (at, sum) = (i, default(float));
                for (int k = 0; k < (i & 3) + 1; k++)
                {
                    if ((FieldAddressWork(i + k) & 1) != 0) at = i + k * 7;
                    sum = sum + items[at];
                }
                o[i] = sum;
            });
            await ChosenAddressCheck<byte>(accelerator, ChosenAddressLoopByteKernel, i => (byte)(i * 5), (items, o, i) =>
            {
                var (at, sum) = (i, default(byte));
                for (int k = 0; k < (i & 3) + 1; k++)
                {
                    if ((FieldAddressWork(i + k) & 1) != 0) at = i + k * 7;
                    sum = (byte)(sum + items[at]);
                }
                o[i] = sum;
            });
            await ChosenAddressCheck<short>(accelerator, ChosenAddressLoopShortKernel, i => (short)(i * 321), (items, o, i) =>
            {
                var (at, sum) = (i, default(short));
                for (int k = 0; k < (i & 3) + 1; k++)
                {
                    if ((FieldAddressWork(i + k) & 1) != 0) at = i + k * 7;
                    sum = (short)(sum + items[at]);
                }
                o[i] = sum;
            });
            await ChosenAddressCheck<Half>(accelerator, ChosenAddressLoopHalfKernel, i => (Half)(float)(i & 31), (items, o, i) =>
            {
                var (at, sum) = (i, default(Half));
                for (int k = 0; k < (i & 3) + 1; k++)
                {
                    if ((FieldAddressWork(i + k) & 1) != 0) at = i + k * 7;
                    sum = (Half)((float)sum + (float)items[at]);
                }
                o[i] = sum;
            });
        });

        [TestMethod]
        public async Task ChosenAddress_InAFunction() => await RunTest(async accelerator =>
        {
            await ChosenAddressCheck<int>(accelerator, ChosenAddressFunctionIntKernel, i => i * 3, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : i + 40];
                o[i] = e + FieldAddressWork(i + 1);
            });
            await ChosenAddressCheck<long>(accelerator, ChosenAddressFunctionLongKernel, i => i * 0x700000001L, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : i + 40];
                o[i] = e + FieldAddressWork(i + 1) * 0x100000001L;
            });
            await ChosenAddressCheck<double>(accelerator, ChosenAddressFunctionDoubleKernel, i => i * 0.25, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : i + 40];
                o[i] = e + (FieldAddressWork(i + 1) & 1023);
            });
            await ChosenAddressCheck<float>(accelerator, ChosenAddressFunctionFloatKernel, i => i * 0.5f, (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : i + 40];
                o[i] = e + (FieldAddressWork(i + 1) & 1023);
            });
            await ChosenAddressCheck<byte>(accelerator, ChosenAddressFunctionByteKernel, i => (byte)(i * 5), (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : i + 40];
                o[i] = (byte)(e + FieldAddressWork(i + 1));
            });
            await ChosenAddressCheck<short>(accelerator, ChosenAddressFunctionShortKernel, i => (short)(i * 321), (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : i + 40];
                o[i] = (short)(e + FieldAddressWork(i + 1));
            });
            await ChosenAddressCheck<Half>(accelerator, ChosenAddressFunctionHalfKernel, i => (Half)(float)(i & 31), (items, o, i) =>
            {
                var e = items[(FieldAddressWork(i) & 1) == 0 ? i : i + 40];
                o[i] = (Half)((float)e + (FieldAddressWork(i + 1) & 3));
            });
        });

        [TestMethod]
        public async Task ChosenAddress_IsWrittenThrough() => await RunTest(async accelerator =>
        {
            await ChosenAddressCheck<int>(accelerator, ChosenAddressStoreIntKernel, i => i * 3, (items, o, i) =>
            {
                int at = (FieldAddressWork(i) & 1) == 0 ? i : i + ChosenAddressCount;
                o[at] = o[at] + FieldAddressWork(i);
            });
            await ChosenAddressCheck<long>(accelerator, ChosenAddressStoreLongKernel, i => i * 0x700000001L, (items, o, i) =>
            {
                int at = (FieldAddressWork(i) & 1) == 0 ? i : i + ChosenAddressCount;
                o[at] = o[at] + FieldAddressWork(i) * 0x100000001L;
            });
            await ChosenAddressCheck<double>(accelerator, ChosenAddressStoreDoubleKernel, i => i * 0.25, (items, o, i) =>
            {
                int at = (FieldAddressWork(i) & 1) == 0 ? i : i + ChosenAddressCount;
                o[at] = o[at] + (FieldAddressWork(i) & 1023);
            });
            await ChosenAddressCheck<float>(accelerator, ChosenAddressStoreFloatKernel, i => i * 0.5f, (items, o, i) =>
            {
                int at = (FieldAddressWork(i) & 1) == 0 ? i : i + ChosenAddressCount;
                o[at] = o[at] + (FieldAddressWork(i) & 1023);
            });
            await ChosenAddressCheck<byte>(accelerator, ChosenAddressStoreByteKernel, i => (byte)(i * 5), (items, o, i) =>
            {
                int at = (FieldAddressWork(i) & 1) == 0 ? i : i + ChosenAddressCount;
                o[at] = (byte)(o[at] + FieldAddressWork(i));
            });
            await ChosenAddressCheck<short>(accelerator, ChosenAddressStoreShortKernel, i => (short)(i * 321), (items, o, i) =>
            {
                int at = (FieldAddressWork(i) & 1) == 0 ? i : i + ChosenAddressCount;
                o[at] = (short)(o[at] + FieldAddressWork(i));
            });
            await ChosenAddressCheck<Half>(accelerator, ChosenAddressStoreHalfKernel, i => (Half)(float)(i & 31), (items, o, i) =>
            {
                int at = (FieldAddressWork(i) & 1) == 0 ? i : i + ChosenAddressCount;
                o[at] = (Half)((float)o[at] + (FieldAddressWork(i) & 3));
            });
        });

        [TestMethod]
        public async Task ChosenAddress_OfAFieldAndOfALocalArray() => await RunTest(async accelerator =>
        {
            const int N = ChosenAddressCount;
            var items = Enumerable.Range(0, N).Select(i => new FieldAddressItem { A = i, In = new FieldAddressInner { P = -i, Q = i * 0x300000007L } }).ToArray();
            using var input = accelerator.Allocate1D(items);
            using var output = accelerator.Allocate1D<long>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<FieldAddressItem>, ArrayView<long>>(ChosenAddressFieldKernel)(N, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<long>();
            for (int i = 0; i < N; i++)
            {
                var own = Enumerable.Range(0, 8).Select(k => i * k).ToArray();
                own[(i & 2) == 0 ? i & 7 : (i + 3) & 7] += 1000;
                long want = items[(FieldAddressWork(i) & 1) == 0 ? i : i ^ 1].In.Q * 3 + own[i & 7] - own[(i + 3) & 7] * 5;
                if (got[i] != want) throw new Exception($"o[{i}] = {got[i]}, expected {want}");
            }
        });

        [TestMethod]
        public async Task ChosenAddress_OfDifferentBuffersOrLocals_RunsOrIsRefused() => await RunTest(async accelerator =>
        {
            const int N = ChosenAddressCount;
            bool refuses = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL;
            var (a, b) = (Enumerable.Range(0, N).Select(i => i * 5).ToArray(), Enumerable.Range(0, N).Select(i => ~i).ToArray());
            using var da = accelerator.Allocate1D(a);
            using var db = accelerator.Allocate1D(b);
            using var output = accelerator.Allocate1D<int>(N);
            foreach (bool locals in new[] { false, true })
            {
                if (await ChosenViewRunOrRefused(accelerator, refuses, async () =>
                {
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(
                        locals ? ChosenAddressLocalsKernel : ChosenAddressBuffersKernel)(N, da.View, db.View, output.View);
                    await accelerator.SynchronizeAsync();
                })) continue;
                var got = await output.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++)
                {
                    bool first = (FieldAddressWork(i) & 1) == 0;
                    int want = locals ? (a[i] + (first ? 1000 : 0)) * 3 + b[i] + (first ? 0 : 1000) : (first ? a[i] : b[i]) + 1;
                    if (got[i] != want) throw new Exception($"{(locals ? "locals" : "buffers")}: o[{i}] = {got[i]}, expected {want}");
                }
            }
        });
    }
}
