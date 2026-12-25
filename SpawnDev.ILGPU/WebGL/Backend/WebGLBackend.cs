using System.Diagnostics.CodeAnalysis;
// ---------------------------------------------------------------------------------------
//                                 SpawnDev.ILGPU.WebGL
//                        Copyright (c) 2024 SpawnDev Project
//
// File: WebGLBackend.cs
//
// WebGL2/GLSL backend for ILGPU.
// Compiles ILGPU IR to GLSL ES 3.0 vertex shader code using Transform Feedback
// to emulate compute shaders via the CodeGeneratorBackend pattern.
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Backends;
using global::ILGPU.Backends.EntryPoints;
using global::ILGPU.IR;
using global::ILGPU.IR.Transformations;
using global::ILGPU.IR.Analyses;
using global::ILGPU.IR.Intrinsics;
using global::ILGPU.IR.Types;
using global::ILGPU.Runtime;
using System.Reflection;
using System.Text;

namespace SpawnDev.ILGPU.WebGL.Backend
{
    /// <summary>
    /// WebGL2/GLSL backend for ILGPU.
    /// Compiles ILGPU IR to GLSL ES 3.0 vertex shader code using the CodeGeneratorBackend pattern.
    /// Transform Feedback captures output from vertex shader to emulate compute shader buffers.
    /// </summary>
    public class WebGLBackend : CodeGeneratorBackend<
        GLSLIntrinsic.Handler,
        GLSLCodeGenerator.GeneratorArgs,
        GLSLCodeGenerator,
        StringBuilder>
    {
        /// <summary>
        /// The backend type constant for WebGL.
        /// </summary>
        public const BackendType BackendTypeWebGL = BackendType.WebGL;

        /// <summary>
        /// Controls whether verbose logging is enabled.
        /// </summary>
        public static bool VerboseLogging { get; set; } = false;

        /// <summary>
        /// Enables shader caching.
        /// </summary>
        public static bool EnableShaderCaching { get; set; } = true;

        /// <summary>
        /// Computes 64-bit integer arithmetic in 32 bits where only its low 32 bits are read: the element index of a view
        /// access, the offset of a sub-view, a conversion to a 32-bit or narrower integer
        /// (<see cref="global::ILGPU.IR.Transformations.NarrowLowWordArithmetic"/>). Results are identical; the shader
        /// loses its emulated 64-bit calls for that arithmetic. True by default; false keeps the 64-bit arithmetic.
        /// </summary>
        public static bool NarrowInt64LowWordArithmetic { get; set; } = true;

        /// <summary>
        /// Stores the last generated GLSL source for debugging.
        /// </summary>
        public static string? LastGeneratedGLSL { get; set; }

        /// <summary>
        /// Writes a message to the console.
        /// Caller MUST check <see cref="VerboseLogging"/> BEFORE constructing the message string
        /// to avoid allocating interpolated strings when logging is disabled.
        /// </summary>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        public static void Log(string message) => Console.WriteLine(message);

        #region Instance

        /// <summary>
        /// The configuration options for this backend.
        /// </summary>
        public WebGLBackendOptions Options { get; }

        /// <summary>
        /// Effective F64 emulation mode for this backend. Defaults to <c>Options.F64Emulation</c>
        /// at construction time and can be promoted at runtime via <see cref="WebGLAccelerator.F64Mode"/>
        /// for callers that need to switch between Dekker and Ozaki without recreating the
        /// backend (e.g. <c>AcceleratorRequirements.RequiresFloat64Strict</c> applied after
        /// the accelerator already exists). Codegen reads this property, so changing it
        /// will affect kernels compiled AFTER the change. Cached compiled kernels still
        /// reflect the mode in effect when they were generated; callers that depend on
        /// re-compilation after a mode flip should clear the kernel cache.
        /// </summary>
        public F64EmulationMode F64Mode
        {
            // An F64EmulationScope of the current async flow wins: it compiles that flow's kernels in its mode without
            // touching the backend's own setting, which other interleaved loads keep using.
            get => F64EmulationScope.Current ?? f64Mode;
            set => f64Mode = value;
        }
        private F64EmulationMode f64Mode;

        /// <summary>The f64 mode is part of the compiled-kernel cache key: the same method compiled in two modes is two kernels.</summary>
        public override int KernelCacheVariant => (int)F64Mode | (GuardAppleCompiler ? 0x100 : 0);

        /// <summary>
        /// Guard the generated GLSL against Apple's Metal shader compiler (Chrome and Safari on Apple devices run WebGL through
        /// ANGLE's Metal backend): it regroups the double-float library's error terms, so an emulated double lost its low half,
        /// and it miscompiled a loop of emulated 64-bit accumulators (Apple M4 / M6, 2026-12-15). On: every rounded value of
        /// the f64 library goes through <c>_f64_keep</c>, and integer vectors carried across a loop back edge through an
        /// opaque OR. Off elsewhere: the f64 guard roughly doubled D3D's compile time of a heavy double kernel (38 s to 87 s
        /// cold on an RTX 4070, failing the link under load). <see cref="WebGLAccelerator"/> sets it from the renderer
        /// string (<see cref="IsAppleRenderer"/>); set it before loading kernels.
        /// </summary>
        public bool GuardAppleCompiler { get; set; }

        /// <summary>The artifact-profile feature of a backend with <see cref="GuardAppleCompiler"/> on.</summary>
        public const string AppleGuardFeature = "webgl:apple-guard";

        /// <summary>True when a WebGL renderer string names an Apple GPU or ANGLE's Metal backend.</summary>
        /// <param name="renderer">The unmasked renderer string (<c>WEBGL_debug_renderer_info</c>), or null.</param>
        public static bool IsAppleRenderer(string? renderer) =>
            renderer != null && (renderer.Contains("Metal", StringComparison.OrdinalIgnoreCase)
                || renderer.Contains("Apple", StringComparison.OrdinalIgnoreCase));

        /// <summary>True if f64 emulation is enabled (Dekker or Ozaki).</summary>
        internal bool EnableF64Emulation => F64Mode != F64EmulationMode.Disabled;

        /// <summary>True if using Ozaki quad-float f64 emulation.</summary>
        internal bool UseOzakiF64Emulation => F64Mode == F64EmulationMode.Ozaki;

        /// <summary>True if using the Ieee binary64 emulation (the emu_f64i struct: the IEEE bit pattern).</summary>
        internal bool UseIeeeF64Emulation => F64Mode == F64EmulationMode.Ieee;

        /// <summary>The GLSL type of an emulated double: vec2 (Dekker), vec4 (Ozaki) or emu_f64i (Ieee).</summary>
        internal string F64TypeName => UseIeeeF64Emulation ? "emu_f64i" : UseOzakiF64Emulation ? "vec4" : "vec2";

        /// <summary>True when <paramref name="glslType"/> is this backend's emulated-double type.</summary>
        internal bool IsF64Type(string? glslType) => EnableF64Emulation && glslType == F64TypeName;

        /// <summary>Always true — i64 emulation is required by ILGPU IR.</summary>
        internal bool EnableI64Emulation => true;

        /// <summary>
        /// Creates a new WebGL backend with default options.
        /// </summary>
        public WebGLBackend(Context context)
            : this(context, WebGLBackendOptions.Default)
        {
        }

        /// <summary>
        /// Creates a new WebGL backend with the specified options.
        /// </summary>
        public WebGLBackend(Context context, WebGLBackendOptions options)
            : base(
                  context,
                  new WebGLCapabilityContext(),
                  BackendTypeWebGL,
                  new WebGLArgumentMapper(context))
        {
            Options = options ?? WebGLBackendOptions.Default;
            F64Mode = Options.F64Emulation;

            // BEFORE InitIntrinsicProvider: the provider SNAPSHOTS the registered implementations, so anything
            // registered after it never reaches this backend's IR passes (RegisterMathIntrinsics' redirects only
            // take effect for a SECOND backend on the same Context - a known inconsistency, left as is here).
            RegisterExactRemainder();
            // IntrinsicMath.Dot4I8Packed / Dot4U8Packed: no native packed dot product, the exact four-term form
            RegisterRedirect(typeof(global::ILGPU.IntrinsicMath).GetMethod(nameof(global::ILGPU.IntrinsicMath.Dot4I8Packed))!,
                typeof(global::ILGPU.IntrinsicMath).GetMethod(nameof(global::ILGPU.IntrinsicMath.Dot4I8PackedSoftware))!);
            RegisterRedirect(typeof(global::ILGPU.IntrinsicMath).GetMethod(nameof(global::ILGPU.IntrinsicMath.Dot4U8Packed))!,
                typeof(global::ILGPU.IntrinsicMath).GetMethod(nameof(global::ILGPU.IntrinsicMath.Dot4U8PackedSoftware))!);
            // IntrinsicMath.Accurate.Keep: the identity (this backend's compiler does not reassociate float math)
            RegisterRedirect(typeof(global::ILGPU.IntrinsicMath.Accurate).GetMethod(nameof(global::ILGPU.IntrinsicMath.Accurate.Keep))!,
                typeof(global::ILGPU.IntrinsicMath.Accurate).GetMethod(nameof(global::ILGPU.IntrinsicMath.Accurate.KeepIdentity))!);
            RegisterSoftFusedMultiplyAdd();
            // WORKAROUND: no C# accurate math (BrowserAccurateMath) on WebGL. NVIDIA's Direct3D 11 driver (Chrome's and
            // Firefox's default WebGL path on Windows) miscompiles shaders that hold those functions next to the log helpers,
            // with interleaved transform feedback: the accurate atan2 returned 0 / NaN / Infinity (its HLSL byte-identical to a
            // shader that is right; AMD, Intel and WARP are right; https://github.com/LostBeard/webgl-d3d11-tf-miscompile,
            // NVIDIA bug 7244104, https://issues.chromium.org/issues/596544067), and with the accurate exp a softmax
            // cross-entropy's log returned NaN (SoftmaxCrossEntropy_LoopExpThenLog_MatchesHost; SpawnDev.ILGPU.ML training,
            // Tuvok 2026-12-14). So exp / tanh / sinh / cosh / asin / acos / atan stay GLSL's own on WebGL, as in 5.4.74
            // (TJ, 2026-12-14: option A); pow and atan2 are GLSL helpers (_f32_pow / _f32_atan2, F32PowAtan2Functions), which
            // pass next to the log helpers. Accurate GLSL versions of the others: 5.4.76, tested against that softmax shape.
            InitIntrinsicProvider();
            RegisterMathIntrinsics();

            InitializeKernelTransformers(builder =>
            {
                // A helper taking a pointer/view must never survive as a call: the fn-def generator cannot
                // marshal addresses (it typed a LocalMemory view ptr<storage> and Tint rejected the shader -
                // InlineAddressParameterCalls). Inline them past the Inliner's budget, then tidy the CFG.
                // .Empty: run on every method, not only ones an earlier pass flagged.
                builder.Add(Transformer.Create(
                    TransformerConfiguration.Empty,
                    // GLSL cannot implement assertions or debug output; drop them so their operands die in the DCE below.
                    new RemoveDebugOperations(),
                    // As on WebGPU: Accelerator.CurrentType -> WebGL with its compares folded, so the
                    // UnreachableCodeElimination below drops `if (CudaAsm.IsSupported)` branches.
                    new BrowserAcceleratorSpecializer(global::ILGPU.Runtime.AcceleratorType.WebGL, PointerType),
                    // Transform feedback takes one element per store and thread, so a loop that stores works only when each
                    // round has its own store. The optimizer leaves a loop around a large call a loop; here, before the calls
                    // that store are inlined, those loops are unrolled (RefStructState_ThroughNestedHelpers_MatchesHost).
                    new LoopUnrolling(LoopUnrolling.DefaultMaxUnrollFactor, storingCallsOnly: true),
                    new InlineAddressParameterCalls(),
                    // As on WebGPU: a call inlined here ran past SSA construction, so a struct whose address it took is
                    // still an alloca, and a struct alloca holding a view became a GLSL struct local built from an
                    // undeclared view value with its field loads left out (StructViewMethod_LeftACall_MatchesHost).
                    new SSAConstruction(),
                    new RedundantPhiElimination(),
                    // `fixed int V[4]` and inline arrays in a local structure, with an index: they become arrays of the kernel.
                    new LowerStructureArrays(),
                    new LowerStructures(),
                    // A call inlined above can turn a branch condition into a constant (SSA of a getter on
                    // `default(T)`); fold it before codegen, which refuses warp operations even in a dead branch
                    // (Tuvok's `if (default(TStruct).Flag)`, 2026-11-09).
                    new UnreachableCodeElimination(),
                    new SimplifyControlFlow(),
                    // `var t = a; a = b; b = t;` with two arrays of the kernel: they become one, and its part is chosen.
                    new MergeChosenArrays(),
                    // `*(int*)((byte*)p + 4)`, `p++`: there is no pointer arithmetic; from the bytes follow index and field.
                    new LowerPointerArithmetic(),
                    // `ref (c ? ref a[i] : ref a[j])`: GLSL has no pointers; the index is chosen instead.
                    new ChooseElementIndices(),
                    // `v = c ? a : b`: a branch for each of them where v is used; for parts of one view the start is chosen.
                    new BranchOnChosenMemory(minimum: 1),
                    // `view[(long)u]` with a uint is indexed with 32 bits, as with an int.
                    new ShortenElementIndices(),
                    // As on WebGPU: 64-bit integers are emulated, and a view is indexed with an int. Index arithmetic done
                    // in `long` whose low word is all that is read is computed in int instead.
                    new NarrowLowWordArithmetic(narrowViewIndices: true, () => NarrowInt64LowWordArithmetic),
                    new DeadCodeElimination()));
            });

            // XMath hard reference removed — loaded dynamically via reflection
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated argument mapper.
        /// </summary>
        public new WebGLArgumentMapper ArgumentMapper =>
            base.ArgumentMapper as WebGLArgumentMapper;

        #endregion

        #region Methods

        /// <summary>
        /// The IR multiply-add (Math(F).FusedMultiplyAdd) rounds ONCE. GLSL ES 3.0 has no fma() (the old path was a * b + c, two roundings),  so an f32 multiply-add compiles
        /// <see cref="SoftFma.FusedMultiplyAddF32Integer"/> (integer arithmetic only, which no shader compiler
        /// contracts), bit-identical to .NET. MultiplyAddEstimate keeps the fast a * b + c. Emulated f64 is not IEEE
        /// binary64, so its multiply-add stays the f64 helper. Registered BEFORE InitIntrinsicProvider.
        /// </summary>
        private void RegisterSoftFusedMultiplyAdd()
        {
            GetIntrinsicManager(Context).RegisterTernaryArithmetic(
                global::ILGPU.IR.Values.TernaryArithmeticKind.MultiplyAdd,
                BasicValueType.Float32,
                new WebGLIntrinsic(
                    typeof(SoftFma).GetMethod(nameof(SoftFma.FusedMultiplyAddF32Integer))!,
                    IntrinsicImplementationMode.Redirect));
        }

        private static IntrinsicImplementationManager GetIntrinsicManager(Context context)
        {
            var prop = typeof(Context).GetProperty("IntrinsicManager", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            if (prop == null) throw new InvalidOperationException("Could not find IntrinsicManager property on Context.");
            var manager = (IntrinsicImplementationManager)prop.GetValue(context);
            FixIntrinsicManager(manager);
            return manager;
        }

        private static void FixIntrinsicManager(IntrinsicImplementationManager manager)
        {
            try
            {
                var mgrType = typeof(IntrinsicImplementationManager);
                var containersField = mgrType.GetField("containers", BindingFlags.Instance | BindingFlags.NonPublic);
                if (containersField == null) return;

                var containers = (Array)containersField.GetValue(manager);
                int webGlIndex = (int)BackendTypeWebGL;

                if (webGlIndex >= containers.Length || containers.GetValue(webGlIndex) == null)
                {
                    var containerType = mgrType.GetNestedType("BackendContainer", BindingFlags.NonPublic);
                    var createMethod = containerType.GetMethod("Create", BindingFlags.Static | BindingFlags.Public);

                    if (webGlIndex >= containers.Length)
                    {
                        if (VerboseLogging) Log($"WebGL: Resizing IntrinsicManager containers from {containers.Length} to {webGlIndex + 1}");
                        var newContainers = Array.CreateInstance(containerType, webGlIndex + 1);
                        Array.Copy(containers, newContainers, containers.Length);
                        containers = newContainers;
                        containersField.SetValue(manager, containers);
                    }

                    var newContainer = createMethod.Invoke(null, null);
                    containers.SetValue(newContainer, webGlIndex);
                    if (VerboseLogging) Log("WebGL: Initialized BackendContainer for WebGL.");
                }
                else
                {
                    var containerType = mgrType.GetNestedType("BackendContainer", BindingFlags.NonPublic);
                    var container = containers.GetValue(webGlIndex);
                    var matchersField = containerType.GetField("matchers", BindingFlags.Instance | BindingFlags.NonPublic);
                    var matchers = matchersField.GetValue(container);
                    if (matchers == null)
                    {
                        if (VerboseLogging) Log("WebGL: BackendContainer found but uninitialized. Re-initializing.");
                        var createMethod = containerType.GetMethod("Create", BindingFlags.Static | BindingFlags.Public);
                        var newContainer = createMethod.Invoke(null, null);
                        containers.SetValue(newContainer, webGlIndex);
                    }
                }
            }
            catch (Exception ex)
            {
                if (VerboseLogging) Log($"WebGL: Error fixing IntrinsicManager: {ex}");
            }
        }

        private void RegisterIntrinsic(MethodInfo method, GLSLIntrinsic.Handler handler)
        {
            if (method == null)
            {
                if (VerboseLogging) Log("WebGL: Skipping invalid intrinsic method (null)");
                return;
            }
            if (VerboseLogging) Log($"WebGL: Registering Intrinsic: {method.DeclaringType.Name}.{method.Name}");
            GetIntrinsicManager(Context).RegisterMethod(
                method,
                new WebGLIntrinsic(
                    handler.Method,
                    IntrinsicImplementationMode.GenerateCode));
        }

        private void RegisterIntrinsic([DynamicallyAccessedMembers(global::ILGPU.Util.TrimmingAnnotations.PublicMethods)] Type type, string methodName, GLSLIntrinsic.Handler handler)
        {
            var methods = type.GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => m.Name == methodName);

            bool found = false;
            foreach (var method in methods)
            {
                found = true;
                RegisterIntrinsic(method, handler);
            }
            if (!found)
                if (VerboseLogging) Log($"WebGL: Intrinsic not found: {type.Name}.{methodName}");
        }

        private void RegisterRedirect(MethodInfo original, MethodInfo target)
        {
            if (original == null || target == null) return;
            if (VerboseLogging) Log($"WebGL: Redirecting {original.DeclaringType.Name}.{original.Name} -> {target.DeclaringType.Name}.{target.Name}");
            GetIntrinsicManager(Context).RegisterMethod(
                original,
                new WebGLIntrinsic(
                    target,
                    IntrinsicImplementationMode.Redirect));
        }

        /// <summary>
        /// Float <c>%</c> through <see cref="global::ILGPU.FloatRemainder"/>: the exact truncated remainder C#
        /// defines. The native lowering was <c>x - y * trunc(x / y)</c>, which is not exact - 0.3f % 0.1f gave 0 and
        /// 1e30f % 3.3f gave 0 (2026-10-01). Float64 is the emulated double-float type here and keeps its own f64_rem.
        /// </summary>
        private void RegisterExactRemainder()
        {
            var manager = GetIntrinsicManager(Context);
            manager.RegisterBinaryArithmetic(global::ILGPU.IR.Values.BinaryArithmeticKind.Rem, BasicValueType.Float32,
                new WebGLIntrinsic(((System.Func<float, float, float>)global::ILGPU.FloatRemainder.Rem).Method, IntrinsicImplementationMode.Redirect));
            manager.RegisterMethod(((System.Func<float, float, float>)global::ILGPU.Algorithms.XMath.IEEERemainder).Method,
                new WebGLIntrinsic(((System.Func<float, float, float>)global::ILGPU.FloatRemainder.IEEERemainder).Method, IntrinsicImplementationMode.Redirect));
        }

        [UnconditionalSuppressMessage("Trimming", "IL2060", Justification = "Closes a public generic math method over typeof(float). A primitive needs nothing preserved, and the generic math methods matched here declare no DynamicallyAccessedMembers requirement.")]
        private void RegisterMathIntrinsics()
        {
            var t = typeof(WebGLIntrinsics);

            void Reg(MethodInfo original, MethodInfo wrapper, GLSLIntrinsic.Handler handler)
            {
                if (original == null) return;
                RegisterRedirect(original, wrapper);
                RegisterIntrinsic(wrapper, handler);
            }

            void RegAll([DynamicallyAccessedMembers(global::ILGPU.Util.TrimmingAnnotations.PublicMethods)] Type type, string name, GLSLIntrinsic.Handler handler)
            {
                var methods = type.GetMethods(BindingFlags.Public | BindingFlags.Static)
                    .Where(m => m.Name == name);

                foreach (var m in methods)
                {
                    MethodInfo target = m;
                    if (m.IsGenericMethod)
                    {
                        var gArgs = m.GetGenericArguments();
                        if (gArgs.Length == 1)
                        {
                            try { target = m.MakeGenericMethod(typeof(float)); } catch { continue; }
                        }
                        else continue;
                    }

                    var pTypes = target.GetParameters().Select(p => p.ParameterType).ToArray();
                    var wrapper = t.GetMethod(
                        name,
                        BindingFlags.Public | BindingFlags.Static,
                        null, pTypes, null);

                    if (wrapper != null)
                    {
                        if (VerboseLogging) Log($"WebGL: Mapping {type.Name}.{name}({string.Join(",", pTypes.Select(pt => pt.Name))}) to {t.Name}.{name}");
                        Reg(target, wrapper, handler);
                    }
                    else
                    {
                        var pTypeNames = string.Join(", ", pTypes.Select(pt => pt.Name));
                        if (VerboseLogging) Log($"WebGL: Missing wrapper for {type.Name}.{name}({pTypeNames})");
                    }
                }
            }

            // Unary
            RegAll(typeof(Math), "Abs", GLSLCodeGenerator.GenerateAbs);
            RegAll(typeof(MathF), "Abs", GLSLCodeGenerator.GenerateAbs);
            RegAll(typeof(Math), "Sign", GLSLCodeGenerator.GenerateSign);
            RegAll(typeof(MathF), "Sign", GLSLCodeGenerator.GenerateSign);
            RegAll(typeof(Math), "Round", GLSLCodeGenerator.GenerateRound);
            RegAll(typeof(MathF), "Round", GLSLCodeGenerator.GenerateRound);
            RegAll(typeof(Math), "Truncate", GLSLCodeGenerator.GenerateTruncate);
            RegAll(typeof(MathF), "Truncate", GLSLCodeGenerator.GenerateTruncate);

            // Binary
            RegAll(typeof(Math), "Atan2", GLSLCodeGenerator.GenerateAtan2);
            RegAll(typeof(MathF), "Atan2", GLSLCodeGenerator.GenerateAtan2);
            RegAll(typeof(Math), "Max", GLSLCodeGenerator.GenerateMax);
            RegAll(typeof(MathF), "Max", GLSLCodeGenerator.GenerateMax);
            RegAll(typeof(Math), "Min", GLSLCodeGenerator.GenerateMin);
            RegAll(typeof(MathF), "Min", GLSLCodeGenerator.GenerateMin);
            RegAll(typeof(Math), "Pow", GLSLCodeGenerator.GeneratePow);
            RegAll(typeof(MathF), "Pow", GLSLCodeGenerator.GeneratePow);

            // Ternary
            RegAll(typeof(Math), "Clamp", GLSLCodeGenerator.GenerateClamp);
            RegAll(typeof(MathF), "Clamp", GLSLCodeGenerator.GenerateClamp);
            RegAll(typeof(Math), "FusedMultiplyAdd", GLSLCodeGenerator.GenerateFusedMultiplyAdd);
            RegAll(typeof(MathF), "FusedMultiplyAdd", GLSLCodeGenerator.GenerateFusedMultiplyAdd);

            // IntrinsicMath
            RegAll(typeof(IntrinsicMath), "Abs", GLSLCodeGenerator.GenerateAbs);
            RegAll(typeof(IntrinsicMath), "Min", GLSLCodeGenerator.GenerateMin);
            RegAll(typeof(IntrinsicMath), "Max", GLSLCodeGenerator.GenerateMax);

            // XMath
            try
            {
                var xmathType = Type.GetType("ILGPU.Algorithms.XMath, ILGPU.Algorithms");
                if (xmathType != null)
                {
                    RegAll(xmathType, "Rsqrt", GLSLCodeGenerator.GenerateRsqrt);
                    RegAll(xmathType, "Rcp", GLSLCodeGenerator.GenerateRcp);
                    if (VerboseLogging) Log("WebGL: Registered XMath intrinsics (Rsqrt, Rcp)");
                }
            }
            catch (Exception ex)
            {
                if (VerboseLogging) Log($"WebGL: Error registering XMath intrinsics: {ex.Message}");
            }
        }

        /// <summary>
        /// Creates a new entry point.
        /// </summary>
        protected override EntryPoint CreateEntryPoint(
            in EntryPointDescription entry,
            in BackendContext backendContext,
            in KernelSpecialization specialization) =>
            new EntryPoint(
                entry,
                backendContext.SharedMemorySpecification,
                specialization);

        /// <summary>The generators of a kernel and its functions share state (GeneratorArgs): one after the other, as in a browser.</summary>
        protected override bool GenerateFunctionsInParallel => false;

        /// <summary>
        /// Creates the main kernel builder and initializes generator args.
        /// </summary>
        protected override StringBuilder CreateKernelBuilder(
            EntryPoint entryPoint,
            in BackendContext backendContext,
            in KernelSpecialization specialization,
            out GLSLCodeGenerator.GeneratorArgs data)
        {
            var builder = new StringBuilder();

            builder.AppendLine("#version 300 es");
            builder.AppendLine("//");
            builder.Append("// Generated by SpawnDev.ILGPU.WebGL v");
            builder.AppendLine(Context.Version);
            builder.AppendLine("//");
            builder.AppendLine("precision highp float;");
            builder.AppendLine("precision highp int;");
            builder.AppendLine();

            // Every structured loop runs `for (int _loopN = 0; _loopN < u_loopLimit; _loopN++)` (see
            // GLSLCodeGenerator.GenerateStructuredBody). glWorker.js sets it to int.MaxValue. It is a
            // uniform, not a literal, on purpose: D3D's FXC (ANGLE's compiler on Windows) runs a
            // loop analysis on any loop whose trip count it can see - a literal bound or `while(true)` -
            // that is superlinear in the body; a 65-iteration Blake2b block loop took 140 s to compile
            // with a literal bound and 1.4 s with a uniform one (measured 2026-09-23). The literal was
            // also a correctness bug: a loop past 100000 iterations silently stopped.
            // Declared here, before helper functions, which contain loops too.
            builder.AppendLine("uniform highp int u_loopLimit;");
            builder.AppendLine();
            // Grid size in groups and group size in threads (Grid.Dim / Group.Dim; Grid.Idx / Group.Idx decode
            // gl_VertexID with them, GLSLCodeGenerator device constants). glWorker.js sets them per dispatch. Declared
            // here, before the helper functions, which may read them too.
            builder.AppendLine("uniform highp int u_gridDimX, u_gridDimY, u_gridDimZ; // groups in the grid");
            builder.AppendLine("uniform highp int u_groupDimX, u_groupDimY, u_groupDimZ; // threads in a group");
            builder.AppendLine();
            // The Ieee emulated double is a struct; helper prototypes (emitted before the emulation library) use it.
            if (UseIeeeF64Emulation)
            {
                builder.AppendLine(GLSLEmulationLibrary.IeeeF64StructDeclaration);
                builder.AppendLine();
            }

            // Struct definitions land here so helper functions (emitted next, with
            // struct-typed params) can see the type. The original placeholder in
            // GLSLKernelFunctionGenerator.GenerateHeader still emits, but lands
            // AFTER helpers - removed (replaced with empty) by CreateKernel.
            // (rc.16 fn-def-codegen Bug D, WebGL ordering fix, 2026-05-05.)
            builder.AppendLine("// __STRUCT_DEFS_TOP_PLACEHOLDER__");
            builder.AppendLine();

            // Grid dimension uniforms (needed for 2D/3D index decomposition)
            if (entryPoint.IndexType == IndexType.Index2D || entryPoint.IndexType == IndexType.Index3D)
            {
                builder.AppendLine("uniform int u_grid_width;");
                if (entryPoint.IndexType == IndexType.Index3D)
                    builder.AppendLine("uniform int u_grid_height;");
                builder.AppendLine();
            }

            var typeGenerator = new GLSLTypeGenerator(this, Context.TypeContext);

            data = new GLSLCodeGenerator.GeneratorArgs(
                this,
                typeGenerator,
                entryPoint,
                backendContext.SharedAllocations,
                backendContext.DynamicSharedAllocations);

            return builder;
        }

        /// <summary>
        /// Creates a function-code generator for helper methods.
        /// </summary>
        protected override GLSLCodeGenerator CreateFunctionCodeGenerator(
            Method method,
            Allocas allocas,
            GLSLCodeGenerator.GeneratorArgs data) =>
            new GLSLFunctionGenerator(data, method, allocas);

        /// <summary>
        /// Creates a kernel-code generator for the main entry point.
        /// </summary>
        protected override GLSLCodeGenerator CreateKernelCodeGenerator(
            in AllocaKindInformation sharedAllocations,
            Method method,
            Allocas allocas,
            GLSLCodeGenerator.GeneratorArgs data) =>
            new GLSLKernelFunctionGenerator(data, method, allocas);

        /// <summary>
        /// Creates the final compiled kernel.
        /// </summary>
        #region Shader artifact cache

        /// <summary>
        /// Everything a <see cref="WebGLCompiledKernel"/> holds besides its GLSL, so a kernel can be rebuilt from a cached
        /// artifact without its IR (the process-wide <see cref="ShaderArtifactCache"/>; the WebGL counterpart of WebGPU's
        /// <c>WebGPUKernelMetadata</c>). The lists are the original compiled kernel's own (read-only after compilation).
        /// </summary>
        public sealed record WebGLKernelMetadata
        {
            /// <summary>See <see cref="WebGLCompiledKernel.ParameterBindings"/>.</summary>
            public required IReadOnlyList<KernelParameterBinding> ParameterBindings { get; init; }
            /// <summary>See <see cref="WebGLCompiledKernel.OutputVaryings"/>.</summary>
            public required IReadOnlyList<OutputVaryingInfo> OutputVaryings { get; init; }
            /// <summary>See <see cref="WebGLCompiledKernel.BodyStructManifest"/>.</summary>
            public required IReadOnlyList<BodyStructBindingEntry> BodyStructManifest { get; init; }
            /// <summary>
            /// The GL program id of the kernel the artifact came from. A rebuilt kernel keeps it: its GLSL is identical, so
            /// a GL worker that already linked the program (glWorker.js programCache, which matches id AND source) reuses it
            /// instead of compiling and linking it again.
            /// </summary>
            public required int ProgramId { get; init; }
            /// <summary>The entry point's static shared memory (always 0 on WebGL), for the early (pre-IR) hook.</summary>
            public required int SharedMemoryStaticSize { get; init; }
            /// <summary>Whether the entry point has dynamic shared memory (early hook).</summary>
            public required bool SharedMemoryHasDynamic { get; init; }
            /// <summary>See <see cref="WebGLCompiledKernel.GroupFeatures"/>.</summary>
            public required IReadOnlyList<string> GroupFeatures { get; init; }
        }

        /// <summary>The artifact-cache profile of this backend as configured now (the key's profile segment).</summary>
        internal CapabilityProfile ProfileForThisBackend()
        {
            var features = new HashSet<string>(StringComparer.Ordinal);
            if (GuardAppleCompiler) features.Add(AppleGuardFeature); // guarded GLSL is different code
            CodegenSettingsKey.AddContextSettings(Context, features);
            return new CapabilityProfile
            {
                Backend = AcceleratorType.WebGL,
                Name = "WebGL-runtime",
                Float16Native = false,
                Float64Native = false,
                Float64Mode = F64Mode, // F64EmulationScope-aware: the mode this load compiles in
                Int64Native = false,
                SubGroups = false,
                WarpSize = 1,
                MaxNumThreadsPerGroup = 1, // WebGLILGPUDevice.MaxNumThreadsPerGroup (one vertex per thread)
                MaxStorageBufferBindings = 0,
                EnabledFeatures = features,
            };
        }

        /// <summary>
        /// True when this load may use the artifact cache: on, no <c>SpecializedValue</c> parameter (its value is baked into
        /// the IR upstream, so no complete key exists here), and the default <see cref="NarrowInt64LowWordArithmetic"/>
        /// (off is a diagnostic setting that generates a different shader for the same key, as on WebGPU).
        /// </summary>
        private static bool ArtifactCacheable(System.Reflection.MethodInfo? method) =>
            method != null && ShaderArtifactCache.Enabled && NarrowInt64LowWordArithmetic
            && !ShaderArtifactCache.UsesRuntimeValueSpecialization(method);

        /// <summary>
        /// Early (pre-IR) artifact-cache hook: a kernel whose GLSL this process already generated is rebuilt from the cached
        /// source BEFORE ILGPU builds its IR, so a kernel loaded again (its owner was collected, or the context's compiler
        /// caches were released with <c>ReleaseCompilerCaches</c>) skips IR construction, the IR transformations and the GLSL
        /// generation. Anything else takes the normal path, which registers what it generates.
        /// </summary>
        public override CompiledKernel Compile<TBackendHook>(
            in EntryPointDescription entry,
            in KernelSpecialization specialization,
            TBackendHook backendHook)
        {
            var method = entry.MethodSource;
            if (ArtifactCacheable(method)
                && ShaderArtifactCache.TryPeek(method!, ProfileForThisBackend(), specialization, ShaderArtifactCache.IsExplicitIndexFirst(entry), out var art)
                && art.Source is { } cachedGlsl
                && art.CodegenMetadata is WebGLKernelMetadata meta)
            {
                var entryPoint = new EntryPoint(
                    entry,
                    new SharedMemorySpecification(meta.SharedMemoryStaticSize, meta.SharedMemoryHasDynamic),
                    specialization);
                // the normal path rejects this combination after building the IR; a cached kernel passed it then
                if (!(entryPoint.IsImplicitlyGrouped && entryPoint.SharedMemory.HasSharedMemory))
                {
                    ShaderArtifactCache.CountIrSkippedHit();
                    return FromCachedArtifact(entryPoint, cachedGlsl, meta);
                }
            }
            return base.Compile(entry, specialization, backendHook);
        }

        /// <summary>
        /// Late artifact-cache hook (the IR exists, the GLSL generation is skipped on a hit) and the registration of every
        /// shader this backend generates.
        /// </summary>
        protected override CompiledKernel Compile(
            EntryPoint entryPoint,
            in BackendContext backendContext,
            in KernelSpecialization specialization)
        {
            var method = entryPoint.MethodInfo;
            bool cacheable = ArtifactCacheable(method);
            if (cacheable
                && ShaderArtifactCache.TryGet(method!, ProfileForThisBackend(), specialization, ShaderArtifactCache.IsExplicitIndexFirst(entryPoint.Description), out var art)
                && art.Source is { } cachedGlsl
                && art.CodegenMetadata is WebGLKernelMetadata cachedMeta)
            {
                return FromCachedArtifact(entryPoint, cachedGlsl, cachedMeta);
            }

            var kernel = base.Compile(entryPoint, backendContext, specialization);

            if (cacheable && kernel is WebGLCompiledKernel gk)
            {
                var profile = ProfileForThisBackend();
                ShaderArtifactCache.Register(method!, profile, specialization, ShaderArtifactCache.IsExplicitIndexFirst(entryPoint.Description), new ShaderArtifact
                {
                    Backend = AcceleratorType.WebGL,
                    ProfileCacheKey = profile.ToCacheKeyString(),
                    Source = gk.GLSLSource,
                    CodegenMetadata = new WebGLKernelMetadata
                    {
                        ParameterBindings = gk.ParameterBindings,
                        OutputVaryings = gk.OutputVaryings,
                        BodyStructManifest = gk.BodyStructManifest,
                        ProgramId = gk.ProgramId,
                        SharedMemoryStaticSize = entryPoint.SharedMemory.StaticSize,
                        SharedMemoryHasDynamic = entryPoint.SharedMemory.HasDynamicMemory,
                        GroupFeatures = gk.GroupFeatures,
                    },
                });
            }
            return kernel;
        }

        /// <summary>
        /// A compiled kernel rebuilt from cached GLSL + its metadata (both hooks), keeping the original program id.
        /// <see cref="LastGeneratedGLSL"/> is set as a compile sets it (tests read it after a load).
        /// </summary>
        private WebGLCompiledKernel FromCachedArtifact(EntryPoint entryPoint, string glsl, WebGLKernelMetadata meta)
        {
            LastGeneratedGLSL = glsl;
            return new WebGLCompiledKernel(
                Context,
                entryPoint,
                glsl,
                parameterBindings: meta.ParameterBindings,
                outputVaryings: meta.OutputVaryings,
                bodyStructManifest: meta.BodyStructManifest,
                programId: meta.ProgramId,
                groupFeatures: meta.GroupFeatures);
        }

        #endregion

        protected override CompiledKernel CreateKernel(
            EntryPoint entryPoint,
            CompiledKernel.KernelInfo? kernelInfo,
            StringBuilder builder,
            GLSLCodeGenerator.GeneratorArgs data)
        {
            // All code generation is complete — now emit struct type definitions.
            // Types are discovered lazily during code generation, so we collect them
            // here and replace the top-of-file placeholder (set up in
            // CreateKernelBuilder) BEFORE helper fn definitions, which need the
            // struct types in scope. The kernel-header placeholder in
            // GLSLKernelFunctionGenerator.GenerateHeader is no longer needed for
            // ordering and gets stripped to empty here.
            var structDefs = new StringBuilder();
            data.TypeGenerator.GenerateTypeDefinitions(structDefs, data.BodyStructTypeIdsToSkip);
            // Assemble the final source by mutating the existing StringBuilder IN PLACE, not by chaining
            // String.Replace (each of which allocated a fresh copy of the ENTIRE shader source). On the
            // constrained Blazor WASM managed heap, a large kernel's 5-copy Replace chain over hundreds of
            // compiles in one browser session exhausted the heap → System.OutOfMemoryException in
            // String.Replace under Backend.Compile (the WebGL lane's chronic compile OOM; ~24 tests/full-run).
            // StringBuilder.Replace mutates the builder's own char buffer (no per-step immutable full-string
            // copy), and structDefs is materialized ONCE — cutting per-compile transient string allocation
            // ~5-6×. The builder is a local consumed here (CodeGeneratorBackend returns immediately after
            // CreateKernel), so the in-place mutation is safe. Semantics are identical to the old chain.
            // Forward declarations of every [NoInlining] helper (GeneratorArgs.HelperPrototypes), after the struct definitions
            // their signatures use: a helper may call another one emitted after it. Sorted: the text must not depend on the
            // order the helpers were generated in (5.4.46 deterministic GLSL).
            if (data.HelperPrototypes.Count > 0)
            {
                var protos = new List<string>(data.HelperPrototypes);
                protos.Sort(StringComparer.Ordinal);
                structDefs.AppendLine("// [NoInlining] helper forward declarations");
                foreach (var proto in protos) structDefs.AppendLine(proto);
                structDefs.AppendLine();
            }
            var structDefsStr = structDefs.ToString();
            builder.Replace("// __STRUCT_DEFS_TOP_PLACEHOLDER__\r\n", structDefsStr);
            builder.Replace("// __STRUCT_DEFS_TOP_PLACEHOLDER__\n", structDefsStr);
            // The original kernel-header placeholder. Helpers physically appear
            // before this line in the file (helpers Merge before the kernel's
            // GenerateHeader runs), so replacing this one with struct defs would
            // place them AFTER the helpers that use them - GLSL parse error.
            // Strip it to empty; the top-of-file placeholder above carries the
            // real struct defs.
            builder.Replace("// __STRUCT_DEFS_PLACEHOLDER__\r\n", "");
            builder.Replace("// __STRUCT_DEFS_PLACEHOLDER__\n", "");
            // GLSL ES 3.0: ANGLE crashes on INT_MIN (-2147483648) regardless
            // of representation (even constant-folded expressions). Replace with
            // -2147483647 which is semantically equivalent for bounds checks.
            builder.Replace("int(-2147483648)", "int(-2147483647)");
            var glslSource = GLSLEmulationLibrary.ResolveF32CorrectlyRounded(builder.ToString());
            if (!GuardAppleCompiler)
                glslSource = GLSLEmulationLibrary.WithoutAppleF64Guard(glslSource);

            // Deterministic names (5.4.46): the same kernel compiled again must give byte-identical GLSL, because the text now
            // picks the glWorker program id (WebGLCompiledKernel.ProgramIdFor) and the browser caches compiled shaders by text.
            // Only the IR-id names are renamed (struct_{type id}, fn_{Name}_{method id}): the host builds uniform names such as
            // u_param{N}_f{M} and struct member paths field_{n} from its own counters, so those stay as generated.
            glslSource = ShaderCanonicalNames.Canonicalize(glslSource, out var canonicalNames, static shape =>
                shape.StartsWith("struct_", StringComparison.Ordinal) || shape.StartsWith("fn_", StringComparison.Ordinal));
            for (int b = 0; b < data.ParameterBindings.Count; b++)
            {
                var pb = data.ParameterBindings[b];
                var type = canonicalNames.Rename(pb.GlslType);
                if (!string.Equals(type, pb.GlslType, StringComparison.Ordinal))
                    data.ParameterBindings[b] = new KernelParameterBinding(pb.ParamIndex, pb.BindingIndex, pb.Kind, type, pb.StructFieldCount);
            }
            foreach (var entry in data.BodyStructManifest)
            {
                entry.BindingName = canonicalNames.Rename(entry.BindingName);
                entry.GlslElementType = canonicalNames.Rename(entry.GlslElementType);
            }
            foreach (var varying in data.OutputVaryings)
            {
                // the transform-feedback varyings are named by the host's own scheme; renaming one would unbind it
                if (!string.Equals(canonicalNames.Rename(varying.VaryingName), varying.VaryingName, StringComparison.Ordinal))
                    throw new InvalidOperationException($"WebGL: output varying '{varying.VaryingName}' has an IR-id name; it must not be renamed.");
            }

            if (VerboseLogging)
            {
                Log("--- GENERATED GLSL ---");
                Log(glslSource);
                Log("-----------------------");
            }
            LastGeneratedGLSL = glslSource;
            return new WebGLCompiledKernel(
                Context,
                entryPoint,
                glslSource,
                parameterBindings: data.ParameterBindings,
                outputVaryings: data.OutputVaryings,
                bodyStructManifest: data.BodyStructManifest,
                groupFeatures: data.GroupFeatures.ToArray());
        }

        #endregion
    }

    /// <summary>
    /// WebGL capability context — defines the capabilities of the WebGL2 backend.
    /// </summary>
    public class WebGLCapabilityContext : CapabilityContext
    {
        // WebGL2 has limited capabilities compared to WebGPU
    }

    /// <summary>
    /// Represents a compiled WebGL2/GLSL kernel (vertex shader).
    /// </summary>
    public class WebGLCompiledKernel : CompiledKernel
    {
        /// <summary>
        /// Monotonic source for the glWorker program-cache id (<see cref="ProgramId"/>). MUST be
        /// unique-and-stable, NOT <c>GLSLSource.GetHashCode()</c>: a string hash is non-unique (two
        /// distinct shaders CAN collide on one value) and <c>string.GetHashCode()</c> is volatile under
        /// .NET Wasm Hybrid Globalization. A collision would make the glWorker reuse the WRONG cached GL
        /// program (<c>programCache[programId]</c>, glWorker.js) → the wrong shader runs → silent wrong
        /// output. See Wasm/CLAUDE.md "kernelId MUST be a monotonic unique id".
        /// </summary>
        private static int _nextProgramId = 0;

        /// <summary>
        /// Program ids by GLSL text (5.4.46): a kernel compiled again gives the same GLSL (ShaderCanonicalNames), so it gets the
        /// same id and the glWorker reuses the program it already linked, instead of linking (and keeping) a duplicate. Keyed by
        /// the SHA-256 of the text, not a string hash (see above): distinct shaders never share an id. Distinct ids stay
        /// monotonic.
        /// </summary>
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> s_programIdsByText = new(StringComparer.Ordinal);

        /// <summary>The glWorker program id for a GLSL text: the same text always gets the same id.</summary>
        internal static int ProgramIdFor(string glslSource)
        {
            var key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(glslSource)));
            return s_programIdsByText.GetOrAdd(key, static _ => System.Threading.Interlocked.Increment(ref _nextProgramId));
        }

        /// <summary>
        /// Stable, process-unique id for this kernel's glWorker program-cache slot
        /// (<c>programCache[programId]</c>). Assigned once at compile time; stable across all dispatches
        /// of this compiled kernel and unique across distinct kernels. Replaces the old
        /// <c>GLSLSource.GetHashCode()</c> id, which could collide and run the wrong cached program.
        /// </summary>
        public int ProgramId { get; }

        /// <summary>
        /// The generated GLSL ES 3.0 vertex shader source.
        /// </summary>
        public string GLSLSource { get; }

        /// <summary>
        /// Parameter binding metadata for runtime dispatch.
        /// </summary>
        public IReadOnlyList<KernelParameterBinding> ParameterBindings { get; }

        /// <summary>
        /// Output varying metadata for Transform Feedback.
        /// </summary>
        public IReadOnlyList<OutputVaryingInfo> OutputVaryings { get; }

        /// <summary>
        /// Per-field metadata for body-struct kernel parameters. Empty when no body
        /// struct is present. Consumed by WebGLAccelerator.MarshalArguments to
        /// decompose each body-struct arg into per-field buffer_ref dispatch entries.
        /// </summary>
        public IReadOnlyList<BodyStructBindingEntry> BodyStructManifest { get; }

        /// <summary>
        /// The group-communication features the kernel uses (<c>SharedMemory.Allocate</c>, <c>Group.Barrier</c>,
        /// <c>Group.Broadcast</c>). WebGL runs them exactly in a group of one thread and has no way to run them in a larger
        /// one (no group memory, no barrier), so a launch with more than one thread per group throws
        /// <see cref="SpawnDev.ILGPU.UnsupportedKernelFeatureException"/> naming the first one. Empty for most kernels.
        /// </summary>
        public IReadOnlyList<string> GroupFeatures { get; }

        /// <summary>Creates a compiled WebGL kernel. Null metadata lists become empty lists.</summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="entryPoint">The kernel entry point.</param>
        /// <param name="glslSource">The generated GLSL ES 3.0 vertex shader source.</param>
        /// <param name="parameterBindings">Parameter binding metadata.</param>
        /// <param name="outputVaryings">Transform Feedback output varying metadata.</param>
        /// <param name="bodyStructManifest">Per-field body-struct metadata.</param>
        /// <param name="programId">The program id of the kernel a cached artifact came from (0: from the source).</param>
        /// <param name="groupFeatures">See <see cref="GroupFeatures"/>.</param>
        public WebGLCompiledKernel(
            Context context,
            EntryPoint entryPoint,
            string glslSource,
            IReadOnlyList<KernelParameterBinding>? parameterBindings = null,
            IReadOnlyList<OutputVaryingInfo>? outputVaryings = null,
            IReadOnlyList<BodyStructBindingEntry>? bodyStructManifest = null,
            int programId = 0,
            IReadOnlyList<string>? groupFeatures = null)
            : base(context, entryPoint, null)
        {
            // a kernel rebuilt from the shader-artifact cache passes the id of the kernel its (identical) GLSL came from
            ProgramId = programId > 0 ? programId : ProgramIdFor(glslSource);
            GLSLSource = glslSource;
            ParameterBindings = parameterBindings ?? Array.Empty<KernelParameterBinding>();
            OutputVaryings = outputVaryings ?? Array.Empty<OutputVaryingInfo>();
            BodyStructManifest = bodyStructManifest ?? Array.Empty<BodyStructBindingEntry>();
            GroupFeatures = groupFeatures ?? Array.Empty<string>();
        }
    }

    /// <summary>
    /// Argument mapper for WebGL kernel parameters.
    /// </summary>
    public class WebGLArgumentMapper : ArgumentMapper
    {
        /// <summary>Creates the argument mapper.</summary>
        /// <param name="context">The ILGPU context.</param>
        public WebGLArgumentMapper(Context context) : base(context) { }

        /// <summary>
        /// Maps a view type to its WebGL equivalent.
        /// </summary>
        protected override System.Type MapViewType(System.Type viewType, System.Type elementType)
        {
            return viewType;
        }

        /// <summary>
        /// Maps a view instance for kernel invocation.
        /// </summary>
        protected override void MapViewInstance<TILEmitter, TSource, TTarget>(
            in TILEmitter emitter,
            System.Type viewType,
            in TSource source,
            in TTarget target)
        {
            // View mapping is handled separately for WebGL
        }
    }
}
