using ILGPU;
using ILGPU.IR;
using ILGPU.IR.Intrinsics;
using ILGPU.IR.Values;
using System.Runtime.CompilerServices;

namespace SpawnDev.ILGPU
{
    /// <summary>
    /// WebGPU's math functions where WGSL's own are not accurate enough (measured by BackendTestBase.MathAccuracy on
    /// Chrome / D3D, 2026-12-13): IR redirects to <see cref="IntrinsicMath.Accurate"/>, registered before the intrinsic
    /// provider is built, unless MathMode.Fast. tanh was 114 ulp off, exp 53 ulp near the overflow and flushed results the
    /// subnormals hold, pow 13 ulp, atan2 wrong for subnormal arguments; asin / acos / atan are the device's own in Chrome, and
    /// WGSL (15.7.4.1) allows them an error of 6.8e-5 or 4096 ulp; on Apple Metal also sinh / cosh (sinh(1e-7) = 1.19e-7,
    /// cosh(88.7) 53 ulp; BrowserStack 2026-12-15). The emulated f64 versions evaluate in f32, the
    /// documented contract of F64EmulationMode. Not WebGL: NVIDIA's D3D11 driver miscompiles these next to the log helpers
    /// (WebGLBackend), so WebGL has GLSL helpers for pow / atan2 and GLSL's own for the rest.
    /// </summary>
    public static class BrowserAccurateMath
    {
        // The float functions as NoInlining wrappers: a shader then carries each body once, as a function, instead of
        // a copy per call site (kernels.md, NoInlining). IntrinsicMath.Accurate itself stays inlinable for CUDA.

        /// <summary>exp, as a function.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Exp(float x) => IntrinsicMath.Accurate.Exp(x);

        /// <summary>tanh, as a function.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Tanh(float x) => IntrinsicMath.Accurate.Tanh(x);

        /// <summary>sinh, as a function (WGSL's own sinh on Apple Metal: sinh(1e-7) = 1.19e-7, 2026-12-15).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Sinh(float x) => IntrinsicMath.Accurate.Sinh(x);

        /// <summary>cosh, as a function (WGSL's own cosh on Apple Metal: 53 ulp at 88.7).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Cosh(float x) => IntrinsicMath.Accurate.Cosh(x);

        /// <summary>pow, as a function: the FMA-free version (fma is an integer routine on these backends).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Pow(float x, float y) => IntrinsicMath.Accurate.PowWithoutFma(x, y);

        /// <summary>atan2, as a function.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Atan2(float y, float x) => IntrinsicMath.Accurate.Atan2(y, x);

        /// <summary>asin, as a function (WGSL's own: 3528 ulp at 0.5 on Mesa's lavapipe, 2026-12-25).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Asin(float x) => IntrinsicMath.Accurate.Asin(x);

        /// <summary>acos, as a function (WGSL's own: 525 ulp at 0.5 on Mesa's lavapipe).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Acos(float x) => IntrinsicMath.Accurate.Acos(x);

        /// <summary>atan, as a function.</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        public static float Atan(float x) => IntrinsicMath.Accurate.Atan(x);

        /// <summary>exp of an emulated double, in f32.</summary>
        public static double Exp(double x) => Exp((float)x);

        /// <summary>tanh of an emulated double, in f32.</summary>
        public static double Tanh(double x) => Tanh((float)x);

        /// <summary>sinh of an emulated double, in f32.</summary>
        public static double Sinh(double x) => Sinh((float)x);

        /// <summary>cosh of an emulated double, in f32.</summary>
        public static double Cosh(double x) => Cosh((float)x);

        /// <summary>asin of an emulated double, in f32.</summary>
        public static double Asin(double x) => Asin((float)x);

        /// <summary>acos of an emulated double, in f32.</summary>
        public static double Acos(double x) => Acos((float)x);

        /// <summary>atan of an emulated double, in f32.</summary>
        public static double Atan(double x) => Atan((float)x);

        /// <summary>pow of emulated doubles, in f32.</summary>
        public static double Pow(double x, double y) => Pow((float)x, (float)y);

        /// <summary>atan2 of emulated doubles, in f32.</summary>
        public static double Atan2(double y, double x) => Atan2((float)y, (float)x);

        /// <summary>
        /// Registers the redirects for <paramref name="backendSpecific"/> on the given manager. The factory makes the
        /// backend's intrinsic type around a method.
        /// </summary>
        internal static void Register(
            IntrinsicImplementationManager manager,
            System.Func<System.Reflection.MethodInfo, IntrinsicImplementation> factory)
        {
            void Unary(UnaryArithmeticKind kind, System.Func<float, float> f32, System.Func<double, double> f64)
            {
                manager.RegisterUnaryArithmetic(kind, BasicValueType.Float32, factory(f32.Method));
                manager.RegisterUnaryArithmetic(kind, BasicValueType.Float64, factory(f64.Method));
            }
            void Binary(BinaryArithmeticKind kind, System.Func<float, float, float> f32, System.Func<double, double, double> f64)
            {
                manager.RegisterBinaryArithmetic(kind, BasicValueType.Float32, factory(f32.Method));
                manager.RegisterBinaryArithmetic(kind, BasicValueType.Float64, factory(f64.Method));
            }
            Unary(UnaryArithmeticKind.ExpF, Exp, Exp);
            Unary(UnaryArithmeticKind.TanhF, Tanh, Tanh);
            Unary(UnaryArithmeticKind.SinhF, Sinh, Sinh);
            Unary(UnaryArithmeticKind.CoshF, Cosh, Cosh);
            Unary(UnaryArithmeticKind.AsinF, Asin, Asin);
            Unary(UnaryArithmeticKind.AcosF, Acos, Acos);
            Unary(UnaryArithmeticKind.AtanF, Atan, Atan);
            Binary(BinaryArithmeticKind.PowF, Pow, Pow);
            Binary(BinaryArithmeticKind.Atan2F, Atan2, Atan2);
        }
    }
}
