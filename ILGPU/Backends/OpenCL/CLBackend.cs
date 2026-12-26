// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLBackend.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.OpenCL.Transformations;
using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Transformations;
using ILGPU.IR.Values;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using ILGPU.Util;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace ILGPU.Backends.OpenCL
{
    /// <summary>
    /// Represents an OpenCL source backend.
    /// </summary>
    public sealed class CLBackend :
        CodeGeneratorBackend<
            CLIntrinsic.Handler,
            CLCodeGenerator.GeneratorArgs,
            CLCodeGenerator,
            StringBuilder>
    {
        /// <summary>
        /// The global memory alignment the pointer alignment analysis assumes for global views (bytes): the size of the
        /// widest vector access the code generator emits (float4 / int4).
        /// </summary>
        public const int GlobalMemoryAlignment = 16;

        #region Static

        /// <summary>
        /// Represents the minimum OpenCL C version that is required.
        /// </summary>
        public static readonly CLCVersion MinimumVersion = CLCVersion.CL20;

        #endregion

        #region Instance

        /// <summary>
        /// Returns the list of enabled OpenCL extensions.
        /// </summary>
        private readonly string extensions;

        /// <summary>
        /// The helper that stores a packed 4-bit integer.
        /// </summary>
        private readonly string qint4Store;

        /// <summary>
        /// The name of the helper that stores a packed 4-bit integer.
        /// </summary>
        internal const string QInt4StoreName = "_qint4_store";

        /// <summary>
        /// Constructs a new OpenCL source backend.
        /// </summary>
        /// <param name="context">The context to use.</param>
        /// <param name="capabilities">The supported capabilities.</param>
        /// <param name="vendor">The associated major vendor.</param>
        /// <param name="clStdVersion">The OpenCL C version passed to -cl-std.</param>
        public CLBackend(
            Context context,
            CLCapabilityContext capabilities,
            CLDeviceVendor vendor,
            CLCVersion clStdVersion)
            : base(
                  context,
                  capabilities,
                  BackendType.OpenCL,
                  new CLArgumentMapper(context))
        {
            Vendor = vendor;
            CLStdVersion = clStdVersion;

            InitIntrinsicProvider();
            InitializeKernelTransformers(builder =>
            {
                if (!Capabilities.GenericAtomics)
                {
                    // Such a device has no pointers without a named address space: no
                    // functions that take one, and no choice between two memories
                    builder.Add(Transformer.Create(
                        TransformerConfiguration.Empty,
                        new InlineAddressParameterCalls(),
                        new SSAConstruction(),
                        new RedundantPhiElimination(),
                        new LowerStructures(),
                        new UnreachableCodeElimination(),
                        new SimplifyControlFlow(),
                        new BranchOnChosenMemory(minimum: 2),
                        new DeadCodeElimination()));
                }
                var transformerBuilder = Transformer.CreateBuilder(
                    TransformerConfiguration.Empty);
                transformerBuilder.AddBackendOptimizations<CodePlacement.GroupOperands>(
                    new CLAcceleratorSpecializer(
                        PointerType,
                        Context.Properties.EnableIOOperations),
                    context.Properties.InliningMode,
                    context.Properties.OptimizationLevel);
                builder.Add(transformerBuilder.ToTransformer());
            });

            // Build a list of extensions to enable for each OpenCL kernel.
            var extensionBuilder = new StringBuilder();
            foreach (var extensionName in Capabilities.Extensions)
            {
                extensionBuilder.Append("#pragma OPENCL EXTENSION ");
                extensionBuilder.Append(extensionName);
                extensionBuilder.AppendLine(" : enable");
            }

            // ⚠️ OpenCL C lets the compiler contract a * b + c into one fma by DEFAULT, which
            // rounds once: OpenCL then disagreed with .NET, the CPU accelerator, Velocity and
            // Wasm in the last bit (Geordi, SpawnDev.Codecs FLAC LPC, 2026-11-08). Off unless
            // the context opted in; an explicit Math(F).FusedMultiplyAdd still emits fma().
            extensionBuilder.AppendLine(
                context.Properties.FloatingPointContraction
                    ? "#pragma OPENCL FP_CONTRACT ON"
                    : "#pragma OPENCL FP_CONTRACT OFF");

            // Emit Float16 emulation helpers when cl_khr_fp16 is unavailable. CLTypeGenerator
            // promotes Half values to float for compute, so Interop.FloatAsInt(Half) needs to
            // convert the f32 VALUE back to the 16-bit Half BIT PATTERN (not the f32 bits),
            // which AscendingHalf / DescendingHalf radix-sort encodings depend on. The
            // hardware path uses `as_short(half)` directly when shader-fp16 is on; the
            // emulated path calls these helpers instead. They are tiny, no-op when unused,
            // and let the OpenCL compiler optimize out the call when inlined. This helper is the
            // radix FloatAsInt(Half) bit-encoder - its inputs are already representable Half values
            // (widened to f32). 5.4.32: a float -> Half CONVERSION was `(float)(float)x` (no rounding at all;
            // ML's exact fp16 hi + lo split got lo = 0), the old bit encoder truncated and the decoder flushed
            // fp16 subnormals to 0; all three now go through vstore_half_rte / vload_half (IEEE round to
            // nearest even, like CUDA's cvt.rn and the managed / WGSL / GLSL / Wasm paths).
            if (!Capabilities.Float16Native)
            {
                extensionBuilder.AppendLine();
                extensionBuilder.AppendLine("// Float16 helpers (cl_khr_fp16 unavailable - Half emulated as float). vstore_half_rte / vload_half are");
                extensionBuilder.AppendLine("// core OpenCL (no extension) and exact: IEEE round to nearest even, fp16 subnormals, inf and NaN.");
                extensionBuilder.AppendLine("static inline short _f32_to_half_bits(float f) {");
                extensionBuilder.AppendLine("    ushort h; vstore_half_rte(f, 0, (__private half*)&h); return (short)h;");
                extensionBuilder.AppendLine("}");
                extensionBuilder.AppendLine("static inline float _half_bits_to_f32(short h) {");
                extensionBuilder.AppendLine("    ushort u = (ushort)h; return vload_half(0, (__private const half*)&u);");
                extensionBuilder.AppendLine("}");
                extensionBuilder.AppendLine("static inline float _f32_round_half(float f) {");
                extensionBuilder.AppendLine("    ushort h; vstore_half_rte(f, 0, (__private half*)&h); return vload_half(0, (__private const half*)&h);");
                extensionBuilder.AppendLine("}");
                if (Capabilities.Extensions.Contains("cl_khr_fp64"))
                {
                    // a double rounds to fp16 once, as .NET does (through float it could round twice)
                    extensionBuilder.AppendLine("static inline float _f64_round_half(double d) {");
                    extensionBuilder.AppendLine("    ushort h; vstore_half_rte(d, 0, (__private half*)&h); return vload_half(0, (__private const half*)&h);");
                    extensionBuilder.AppendLine("}");
                }
                extensionBuilder.AppendLine();
            }

            // A double demoted with round-to-odd (truncated, last bit set when inexact): rounding that float to bf16 /
            // FP8 / FP4 equals rounding the double once, as the host does (LowPrecisionRounding.DemoteRoundToOdd).
            if (Capabilities.Extensions.Contains("cl_khr_fp64"))
            {
                extensionBuilder.AppendLine();
                extensionBuilder.AppendLine("static inline float _f64_to_f32_rto(double d) {");
                extensionBuilder.AppendLine("    float f = convert_float_rtz(d); uint b = as_uint(f);");
                extensionBuilder.AppendLine("    return as_float((double)f != d ? (b | 1u) : b);");
                extensionBuilder.AppendLine("}");
            }

            // BFloat16 bit-conversion helpers - bf16 is ALWAYS emulated on OpenCL (no native bf16 type;
            // bf16 is the top 16 bits of an fp32, so conversion is pure shifting, not the f16 rebias above).
            // Matches the managed / WGSL / GLSL / Wasm bf16 paths byte-for-byte. NaN preserved (force a
            // mantissa bit). static inline -> the OpenCL compiler strips these if the kernel uses no bf16.
            extensionBuilder.AppendLine();
            extensionBuilder.AppendLine("// BFloat16 bit-conversion helpers (bf16 always emulated as float).");
            extensionBuilder.AppendLine("static inline float _bf16_bits_to_f32(ushort h) {");
            extensionBuilder.AppendLine("    return as_float((uint)h << 16);");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine("static inline ushort _f32_to_bf16_bits(float f) {");
            extensionBuilder.AppendLine("    uint bits = as_uint(f);");
            extensionBuilder.AppendLine("    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) { return (ushort)((bits >> 16) | 0x0040u); }");
            extensionBuilder.AppendLine("    uint lsb = (bits >> 16) & 1u;");
            extensionBuilder.AppendLine("    return (ushort)((bits + 0x7FFFu + lsb) >> 16);");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine();

            // FP8 bit-conversion helpers - both FP8 formats are ALWAYS emulated (no native OpenCL fp8
            // type; even Hopper-class cvt is unavailable through OpenCL C). Direct ports of the managed
            // ConvertFloat8E*M*ToFloat / ConvertFloatToFloat8E*M* (CPU-verified idempotence 0/256), so
            // every representable value round-trips bit-identically. E5M2 (1/5/2 bias 15) is IEEE-style
            // (Inf+NaN); E4M3 (1/4/3 bias 7, "E4M3FN") has NO Inf, single NaN 0x7F, saturates to +-448.
            // static inline -> the OpenCL compiler strips these when the kernel uses no fp8.
            extensionBuilder.AppendLine("// FP8 E5M2 bit-conversion helpers (always emulated as float).");
            extensionBuilder.AppendLine("static inline float _e5m2_bits_to_f32(uchar raw) {");
            extensionBuilder.AppendLine("    uint bits = raw;");
            extensionBuilder.AppendLine("    uint sign = (bits & 0x80u) << 24;");
            extensionBuilder.AppendLine("    uint expo = (bits >> 2) & 0x1Fu;");
            extensionBuilder.AppendLine("    uint mant = bits & 0x03u;");
            extensionBuilder.AppendLine("    if (expo == 0u) {");
            extensionBuilder.AppendLine("        if (mant == 0u) return as_float(sign);");
            extensionBuilder.AppendLine("        uint e = 127u - 15u + 1u; uint m = mant;");
            extensionBuilder.AppendLine("        while ((m & 0x04u) == 0u) { m <<= 1; e -= 1u; }");
            extensionBuilder.AppendLine("        m &= 0x03u; return as_float(sign | (e << 23) | (m << 21));");
            extensionBuilder.AppendLine("    }");
            extensionBuilder.AppendLine("    if (expo == 0x1Fu) return as_float(sign | (0xFFu << 23) | (mant << 21));");
            extensionBuilder.AppendLine("    uint f32Exp = expo - 15u + 127u;");
            extensionBuilder.AppendLine("    return as_float(sign | (f32Exp << 23) | (mant << 21));");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine("static inline uchar _f32_to_e5m2_bits(float f) {");
            extensionBuilder.AppendLine("    uint bits = as_uint(f);");
            extensionBuilder.AppendLine("    uint sign = (bits >> 24) & 0x80u;");
            extensionBuilder.AppendLine("    uint rest = bits & 0x7FFFFFFFu;");
            extensionBuilder.AppendLine("    if (rest > 0x7F800000u) return (uchar)(sign | 0x7Fu);");
            extensionBuilder.AppendLine("    if (rest == 0x7F800000u) return (uchar)(sign | 0x7Cu);");
            extensionBuilder.AppendLine("    int f32Exp = (int)((rest >> 23) & 0xFFu);");
            extensionBuilder.AppendLine("    uint f32Mant = rest & 0x7FFFFFu;");
            extensionBuilder.AppendLine("    int e = f32Exp - 127;");
            extensionBuilder.AppendLine("    if (e > 15) return (uchar)(sign | 0x7Cu);");
            extensionBuilder.AppendLine("    if (e < -14) {");
            extensionBuilder.AppendLine("        if (f32Exp == 0) return (uchar)sign;");
            extensionBuilder.AppendLine("        uint signif = f32Mant | 0x800000u;");
            extensionBuilder.AppendLine("        int shift = (-14 - e) + 21;");
            extensionBuilder.AppendLine("        if (shift > 31) return (uchar)sign;");
            extensionBuilder.AppendLine("        uint m = signif >> shift;");
            extensionBuilder.AppendLine("        uint roundBit = (signif >> (shift - 1)) & 1u;");
            extensionBuilder.AppendLine("        uint sticky = (signif & ((1u << (shift - 1)) - 1u)) != 0u ? 1u : 0u;");
            extensionBuilder.AppendLine("        if (roundBit == 1u && (sticky == 1u || (m & 1u) == 1u)) m += 1u;");
            extensionBuilder.AppendLine("        return (uchar)(sign | (m & 0x03u) | ((m >> 2) << 2));");
            extensionBuilder.AppendLine("    }");
            extensionBuilder.AppendLine("    uint mant2 = f32Mant >> 21;");
            extensionBuilder.AppendLine("    uint round = (f32Mant >> 20) & 1u;");
            extensionBuilder.AppendLine("    uint stick = (f32Mant & 0xFFFFFu) != 0u ? 1u : 0u;");
            extensionBuilder.AppendLine("    uint eField = (uint)(e + 15);");
            extensionBuilder.AppendLine("    uint outBits = (eField << 2) | mant2;");
            extensionBuilder.AppendLine("    if (round == 1u && (stick == 1u || (mant2 & 1u) == 1u)) outBits += 1u;");
            extensionBuilder.AppendLine("    return (uchar)(sign | (outBits & 0x7Fu));");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine();
            extensionBuilder.AppendLine("// FP8 E4M3 (E4M3FN) bit-conversion helpers (always emulated as float; no Inf, saturate to 448).");
            extensionBuilder.AppendLine("static inline float _e4m3_bits_to_f32(uchar raw) {");
            extensionBuilder.AppendLine("    uint bits = raw;");
            extensionBuilder.AppendLine("    uint sign = (bits & 0x80u) << 24;");
            extensionBuilder.AppendLine("    uint expo = (bits >> 3) & 0x0Fu;");
            extensionBuilder.AppendLine("    uint mant = bits & 0x07u;");
            extensionBuilder.AppendLine("    if ((bits & 0x7Fu) == 0x7Fu) return as_float(sign | 0x7FC00000u);");
            extensionBuilder.AppendLine("    if (expo == 0u) {");
            extensionBuilder.AppendLine("        if (mant == 0u) return as_float(sign);");
            extensionBuilder.AppendLine("        uint e = 127u - 7u + 1u; uint m = mant;");
            extensionBuilder.AppendLine("        while ((m & 0x08u) == 0u) { m <<= 1; e -= 1u; }");
            extensionBuilder.AppendLine("        m &= 0x07u; return as_float(sign | (e << 23) | (m << 20));");
            extensionBuilder.AppendLine("    }");
            extensionBuilder.AppendLine("    uint f32Exp = expo - 7u + 127u;");
            extensionBuilder.AppendLine("    return as_float(sign | (f32Exp << 23) | (mant << 20));");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine("static inline uchar _f32_to_e4m3_bits(float f) {");
            extensionBuilder.AppendLine("    uint bits = as_uint(f);");
            extensionBuilder.AppendLine("    uint sign = (bits >> 24) & 0x80u;");
            extensionBuilder.AppendLine("    uint rest = bits & 0x7FFFFFFFu;");
            extensionBuilder.AppendLine("    if (rest >= 0x7F800000u) return (uchar)(sign | 0x7Fu);");
            extensionBuilder.AppendLine("    int f32Exp = (int)((rest >> 23) & 0xFFu);");
            extensionBuilder.AppendLine("    uint f32Mant = rest & 0x7FFFFFu;");
            extensionBuilder.AppendLine("    int e = f32Exp - 127;");
            extensionBuilder.AppendLine("    if (e > 8) return (uchar)(sign | 0x7Fu);"); // fn: e>8 unconditional overflow -> NaN; e==8 rounds below
            extensionBuilder.AppendLine("    if (e < -6) {");
            extensionBuilder.AppendLine("        if (f32Exp == 0) return (uchar)sign;");
            extensionBuilder.AppendLine("        uint signif = f32Mant | 0x800000u;");
            extensionBuilder.AppendLine("        int shift = (-6 - e) + 20;");
            extensionBuilder.AppendLine("        if (shift > 31) return (uchar)sign;");
            extensionBuilder.AppendLine("        uint m = signif >> shift;");
            extensionBuilder.AppendLine("        uint roundBit = (signif >> (shift - 1)) & 1u;");
            extensionBuilder.AppendLine("        uint sticky = (signif & ((1u << (shift - 1)) - 1u)) != 0u ? 1u : 0u;");
            extensionBuilder.AppendLine("        if (roundBit == 1u && (sticky == 1u || (m & 1u) == 1u)) m += 1u;");
            extensionBuilder.AppendLine("        return (uchar)(sign | (m & 0x7Fu));");
            extensionBuilder.AppendLine("    }");
            extensionBuilder.AppendLine("    uint mant3 = f32Mant >> 20;");
            extensionBuilder.AppendLine("    uint round = (f32Mant >> 19) & 1u;");
            extensionBuilder.AppendLine("    uint stick = (f32Mant & 0x7FFFFu) != 0u ? 1u : 0u;");
            extensionBuilder.AppendLine("    uint eField = (uint)(e + 7);");
            extensionBuilder.AppendLine("    uint outBits = (eField << 3) | mant3;");
            extensionBuilder.AppendLine("    if (round == 1u && (stick == 1u || (mant3 & 1u) == 1u)) outBits += 1u;");
            extensionBuilder.AppendLine("    if (outBits >= 0x7Fu) outBits = 0x7Fu;"); // fn: full outBits (incl 0x80 carry) reaching the 0x7F slot -> NaN
            extensionBuilder.AppendLine("    return (uchar)(sign | (outBits & 0x7Fu));");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine();

            // FP4 E2M1 (E2M1FN) bit-conversion helpers - the NVFP4/MXFP4 element format, ALWAYS emulated
            // (no native OpenCL fp4). Direct port of the managed ConvertFloat4E2M1ToFloat /
            // ConvertFloatToFloat4E2M1 (CPU-verified bit-exact to ml_dtypes.float4_e2m1fn). 16 finite codes,
            // NO Inf, NO NaN; magnitudes {0,.5,1,1.5,2,3,4,6}; finite overflow + +-Inf saturate to +-6;
            // NaN -> -0 (0x8). The 4-bit value lives in the LOW NIBBLE of a 1-byte storage element.
            extensionBuilder.AppendLine("// FP4 E2M1 (E2M1FN) bit-conversion helpers (always emulated as float; no Inf/NaN, value in low nibble).");
            extensionBuilder.AppendLine("static inline float _e2m1_bits_to_f32(uchar raw) {");
            extensionBuilder.AppendLine("    uint code = raw & 0x0Fu;");
            extensionBuilder.AppendLine("    uint sign = (code & 0x8u) << 28;");
            extensionBuilder.AppendLine("    uint e = (code >> 1) & 0x3u;");
            extensionBuilder.AppendLine("    uint m = code & 0x1u;");
            extensionBuilder.AppendLine("    if (e == 0u) {");
            extensionBuilder.AppendLine("        if (m == 0u) return as_float(sign);");
            extensionBuilder.AppendLine("        return as_float(sign | (126u << 23));"); // subnormal 0.5
            extensionBuilder.AppendLine("    }");
            extensionBuilder.AppendLine("    uint f32Exp = e - 1u + 127u;");
            extensionBuilder.AppendLine("    return as_float(sign | (f32Exp << 23) | (m << 22));");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine("static inline uchar _f32_to_e2m1_bits(float f) {");
            extensionBuilder.AppendLine("    uint bits = as_uint(f);");
            extensionBuilder.AppendLine("    uint sign = (bits >> 28) & 0x8u;");
            extensionBuilder.AppendLine("    uint rest = bits & 0x7FFFFFFFu;");
            extensionBuilder.AppendLine("    if (rest > 0x7F800000u) return (uchar)0x8u;"); // NaN -> -0
            extensionBuilder.AppendLine("    if (rest >= 0x7F800000u) return (uchar)(sign | 0x7u);"); // +-Inf -> +-6
            extensionBuilder.AppendLine("    int f32Exp = (int)((rest >> 23) & 0xFFu);");
            extensionBuilder.AppendLine("    uint f32Mant = rest & 0x7FFFFFu;");
            extensionBuilder.AppendLine("    int e = f32Exp - 127;");
            extensionBuilder.AppendLine("    if (e > 2) return (uchar)(sign | 0x7u);"); // finite overflow -> +-6
            extensionBuilder.AppendLine("    if (e < 0) {");
            extensionBuilder.AppendLine("        if (f32Exp == 0) return (uchar)sign;"); // +-0
            extensionBuilder.AppendLine("        uint signif = f32Mant | 0x800000u;");
            extensionBuilder.AppendLine("        int shift = (-1 - e) + 23;");
            extensionBuilder.AppendLine("        if (shift > 31) return (uchar)sign;"); // underflow -> +-0
            extensionBuilder.AppendLine("        uint q = signif >> shift;");
            extensionBuilder.AppendLine("        uint roundBit = (signif >> (shift - 1)) & 1u;");
            extensionBuilder.AppendLine("        uint sticky = (signif & ((1u << (shift - 1)) - 1u)) != 0u ? 1u : 0u;");
            extensionBuilder.AppendLine("        if (roundBit == 1u && (sticky == 1u || (q & 1u) == 1u)) q += 1u;");
            extensionBuilder.AppendLine("        return (uchar)(sign | (q & 0x7u));");
            extensionBuilder.AppendLine("    }");
            extensionBuilder.AppendLine("    uint mant1 = f32Mant >> 22;");
            extensionBuilder.AppendLine("    uint round = (f32Mant >> 21) & 1u;");
            extensionBuilder.AppendLine("    uint stick = (f32Mant & 0x1FFFFFu) != 0u ? 1u : 0u;");
            extensionBuilder.AppendLine("    uint eField = (uint)(e + 1);");
            extensionBuilder.AppendLine("    uint outBits = (eField << 1) | mant1;");
            extensionBuilder.AppendLine("    if (round == 1u && (stick == 1u || (mant1 & 1u) == 1u)) outBits += 1u;");
            extensionBuilder.AppendLine("    if (outBits > 0x7u) outBits = 0x7u;"); // carry past +-6 saturates (no larger finite/Inf)
            extensionBuilder.AppendLine("    return (uchar)(sign | (outBits & 0x7u));");
            extensionBuilder.AppendLine("}");
            extensionBuilder.AppendLine();

            // Packed 4-bit (QInt4/QUInt4) STORE: write a single nibble into a 2-nibbles-per-byte
            // buffer. Adjacent elements share a byte and adjacent threads write the two nibbles of
            // the SAME 32-bit word concurrently, so a plain byte read-modify-write would race and
            // clobber. Do an ATOMIC word RMW: each thread only ever clears + sets ITS nibble, and
            // since the nibble masks across threads are disjoint the atomicAnd/atomicOr pair composes
            // correctly regardless of interleaving (same contract as the WebGPU/WebGL sub-word store).
            // The word is found from the element's absolute NIBBLE address (2 * byte address + index):
            // base is a view's first byte, and a packed sub-view starts on any byte, so
            // `(atomic_uint*)base + (index >> 3)` was a misaligned atomic (CL error -9999 on NVIDIA
            // for a sub-view at byte 1). Little-endian: nibble n of a word is bits 4n..4n+3.
            // Generic-address-space C11 atomics (atomic_uint / atomic_fetch_*), matching the rest of
            // the backend's atomics - the buffer pointers are __generic, so a __global-qualified
            // helper param would reject them. Devices without them have named address spaces only.
            // Only in programs that call it (CreateKernel).
            bool generic = Capabilities.GenericAtomics;
            string space = generic ? "" : "global ";
            string word = generic ? "volatile atomic_uint*" : "volatile global uint*";
            string atomic = generic ? "atomic_fetch_" : "atomic_";
            var storeBuilder = new StringBuilder();
            storeBuilder.AppendLine(
                $"static inline void {QInt4StoreName}({space}uchar* base, int index, int value) {{");
            storeBuilder.AppendLine("    size_t nib = ((size_t)base << 1) + (size_t)index;");
            storeBuilder.AppendLine($"    {word} w = ({word})((nib >> 3) << 2);");
            storeBuilder.AppendLine("    int shift = (int)(nib & 7) << 2;");
            storeBuilder.AppendLine($"    {atomic}and(w, ~(0xFu << shift));");
            storeBuilder.AppendLine($"    {atomic}or(w, ((uint)(value & 0xF)) << shift);");
            storeBuilder.AppendLine("}");
            storeBuilder.AppendLine();
            qint4Store = storeBuilder.ToString();

            extensions = extensionBuilder.ToString();
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated major device vendor.
        /// </summary>
        public CLDeviceVendor Vendor { get; }

        /// <summary>
        /// Returns the associated OpenCL C version.
        /// </summary>
        public CLCVersion CLStdVersion { get; }

        /// <summary>
        /// Returns the associated <see cref="Backend.ArgumentMapper"/>.
        /// </summary>
        public new CLArgumentMapper ArgumentMapper =>
            base.ArgumentMapper.AsNotNullCast<CLArgumentMapper>();

        /// <summary>
        /// Returns the capabilities of this accelerator.
        /// </summary>
        public new CLCapabilityContext Capabilities =>
            base.Capabilities.AsNotNullCast<CLCapabilityContext>();

        #endregion

        #region Methods

        /// <summary>
        /// In order: struct types are declared in the order the functions ask for them, and
        /// the source has to be the same in every run (<see cref="ICLProgramStore"/>).
        /// </summary>
        protected override bool GenerateFunctionsInParallel => false;

        /// <summary>
        /// Creates a new <see cref="SeparateViewEntryPoint"/> instance.
        /// </summary>
        protected override EntryPoint CreateEntryPoint(
            in EntryPointDescription entry,
            in BackendContext backendContext,
            in KernelSpecialization specialization) =>
            new SeparateViewEntryPoint(
                entry,
                backendContext.SharedMemorySpecification,
                specialization,
                Context.TypeContext,
                2);

        /// <summary>
        /// Creates a new <see cref="StringBuilder"/> and configures a
        /// <see cref="CLCodeGenerator.GeneratorArgs"/> instance.
        /// </summary>
        protected override StringBuilder CreateKernelBuilder(
            EntryPoint entryPoint,
            in BackendContext backendContext,
            in KernelSpecialization specialization,
            out CLCodeGenerator.GeneratorArgs data)
        {
            // Ensure that all intrinsics can be generated
            backendContext.EnsureIntrinsicImplementations(IntrinsicProvider);

            var builder = new StringBuilder();

            builder.AppendLine("//");
            builder.Append("// Generated by ILGPU v");
            builder.AppendLine(Context.Version);
            builder.AppendLine("//");
            builder.AppendLine(extensions);

            var typeGenerator = new CLTypeGenerator(Context.TypeContext, Capabilities);

            // Pointer alignment information (O1 and above, as the PTX backend): lets Load / Store emit float4 / int4 accesses
            // where the address is provably aligned. A view's element index is in whole elements from its buffer's start
            // (ArrayView.Cast keeps whole elements), and OpenCL buffers start at CL_DEVICE_MEM_BASE_ADDR_ALIGN (at least the
            // largest built-in type: 128 bytes), so global views are assumed GlobalMemoryAlignment-aligned, the 16 bytes a
            // vector access needs. Shared / private arrays are not declared with a vector alignment: only global accesses use it.
            var alignments = Context.Properties.OptimizationLevel >= OptimizationLevel.O1
                ? PointerAlignments.Apply(backendContext.KernelMethod, GlobalMemoryAlignment)
                : PointerAlignments.AlignmentInfo.Empty;

            data = new CLCodeGenerator.GeneratorArgs(
                this,
                typeGenerator,
                entryPoint.AsNotNullCast<SeparateViewEntryPoint>(),
                backendContext.SharedAllocations,
                backendContext.DynamicSharedAllocations,
                GetFunctionSharedArrays(backendContext),
                alignments);
            return builder;
        }

        /// <summary>
        /// Determines the shared arrays each function (but the kernel) needs, itself or for
        /// a function it calls.
        /// </summary>
        private static Dictionary<Method, List<AllocaInformation>>
            GetFunctionSharedArrays(in BackendContext backendContext)
        {
            var arrays = new Dictionary<Method, Dictionary<NodeId, AllocaInformation>>();
            foreach (var (method, allocas) in backendContext)
            {
                var own = new Dictionary<NodeId, AllocaInformation>();
                foreach (var allocaInfo in allocas.SharedAllocations)
                    own.Add(allocaInfo.Alloca.Id, allocaInfo);
                foreach (var allocaInfo in allocas.DynamicSharedAllocations)
                    own.Add(allocaInfo.Alloca.Id, allocaInfo);
                arrays.Add(method, own);
            }

            // Pass them on to the callers until nothing changes
            bool changed = arrays.Values.Any(own => own.Count > 0);
            while (changed)
            {
                changed = false;
                foreach (var (method, own) in arrays)
                {
                    method.Blocks.ForEachValue<MethodCall>(call =>
                    {
                        if (call.Target == method ||
                            !arrays.TryGetValue(call.Target, out var others))
                        {
                            return;
                        }
                        foreach (var (id, allocaInfo) in others)
                            changed |= own.TryAdd(id, allocaInfo);
                    });
                }
            }

            return arrays.
                Where(entry => entry.Value.Count > 0).
                ToDictionary(
                    entry => entry.Key,
                    entry => entry.Value.
                        OrderBy(array => array.Key).
                        Select(array => array.Value).
                        ToList());
        }

        /// <summary>
        /// Creates a new <see cref="CLFunctionGenerator"/>.
        /// </summary>
        protected override CLCodeGenerator CreateFunctionCodeGenerator(
            Method method,
            Allocas allocas,
            CLCodeGenerator.GeneratorArgs data) =>
            new CLFunctionGenerator(data, method, allocas);

        /// <summary>
        /// Generates a new <see cref="CLKernelFunctionGenerator"/>.
        /// </summary>
        protected override CLCodeGenerator CreateKernelCodeGenerator(
            in AllocaKindInformation sharedAllocations,
            Method method,
            Allocas allocas,
            CLCodeGenerator.GeneratorArgs data) =>
            new CLKernelFunctionGenerator(data, method, allocas);

        /// <summary>
        /// Creates a new <see cref="CLCompiledKernel"/>.
        /// </summary>
        protected override CompiledKernel CreateKernel(
            EntryPoint entryPoint,
            CompiledKernel.KernelInfo? kernelInfo,
            StringBuilder builder,
            CLCodeGenerator.GeneratorArgs data)
        {
            var typeBuilder = new StringBuilder();
            data.TypeGenerator.GenerateTypeDeclarations(typeBuilder);
            data.KernelTypeGenerator.GenerateTypeDeclarations(typeBuilder);

            data.TypeGenerator.GenerateTypeDefinitions(typeBuilder);
            data.KernelTypeGenerator.GenerateTypeDefinitions(typeBuilder);

            builder.Insert(0, typeBuilder.ToString());

            var source = builder.ToString();
            if (source.Contains(QInt4StoreName + "(", System.StringComparison.Ordinal))
                source = qint4Store + source;
            var clSource = NodeNames.Number(source);
            return new CLCompiledKernel(
                Context,
                entryPoint.AsNotNullCast<SeparateViewEntryPoint>(),
                kernelInfo,
                clSource,
                CLStdVersion);
        }

        #endregion
    }
}
