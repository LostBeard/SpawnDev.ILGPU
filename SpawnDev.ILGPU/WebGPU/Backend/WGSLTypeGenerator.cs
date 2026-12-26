using global::ILGPU.IR;
using global::ILGPU.IR.Types;
using global::ILGPU.Util;
using ILGPU;
using System.Text;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// Generates internal WGSL type structures that are used inside kernels.
    /// </summary>
    public sealed class WGSLTypeGenerator : DisposeBase
    {
        #region Instance

        private readonly ReaderWriterLockSlim readerWriterLock =
            new ReaderWriterLockSlim(LockRecursionPolicy.SupportsRecursion);
        private readonly Dictionary<TypeNode, string> mapping =
            new Dictionary<TypeNode, string>();

        /// <summary>
        /// Element struct types (16-byte, 4×f32) reached through an <c>AsAligned(&gt;=16)</c>
        /// view load, forced to map to WGSL <c>vec4&lt;f32&gt;</c> for a single 128-bit
        /// vectorized load. Populated by <see cref="WebGPUBackend"/> BEFORE any code generator
        /// runs (opt-in via the <c>AsAligned16()</c> CALL, not the type - so it is contained to
        /// aligned views and never re-lowers an unrelated 4×f32 struct). Because every WGSL type
        /// name flows through this generator, forcing the mapping makes the binding
        /// (<c>array&lt;vec4&lt;f32&gt;&gt;</c>), the element load, and struct construction all
        /// render <c>vec4&lt;f32&gt;</c> consistently; GetField/SetField swizzle field_0..3 to
        /// .x/.y/.z/.w (see <see cref="IsVec4Element"/>).
        /// </summary>
        private readonly HashSet<TypeNode> vec4Structs = new HashSet<TypeNode>();

        /// <summary>
        /// Constructs a new type generator.
        /// </summary>
        internal WGSLTypeGenerator(WebGPUBackend backend, IRTypeContext typeContext)
        {
            Backend = backend;
            TypeContext = typeContext;

            // Declare primitive types
            mapping[typeContext.VoidType] = "void";
            mapping[typeContext.StringType] = "u32"; // Not supported, placeholder

            // Map basic types
            foreach (var basicValueType in IRTypeContext.BasicValueTypes)
            {
                string wgslType = GetBasicValueType(basicValueType);
                if (wgslType != null)
                {
                    var primitiveType = typeContext.GetPrimitiveType(basicValueType);
                    mapping[primitiveType] = wgslType;
                }
            }
        }

        #endregion

        #region Properties


        /// <summary>
        /// Returns the parent backend.
        /// </summary>
        public WebGPUBackend Backend { get; }

        /// <summary>
        /// Returns the underlying type context.
        /// </summary>
        public IRTypeContext TypeContext { get; }

        /// <summary>
        /// Per-kernel override: when set to false, Int64 maps to i32 even if Backend.EnableI64Emulation is true.
        /// Set by GenerateHeader based on whether the kernel parameters actually contain Int64.
        /// When null, falls back to Backend.EnableI64Emulation.
        /// </summary>
        public bool? KernelUsesI64 { get; set; }

        /// <summary>
        /// Per-kernel override: when set to false, Float64 maps to f32 even if Backend.EnableF64Emulation is true.
        /// Set by GenerateHeader based on whether the kernel parameters actually contain Float64.
        /// When null, falls back to Backend.EnableF64Emulation.
        /// </summary>
        public bool? KernelUsesF64 { get; set; }

        /// <summary>
        /// Returns the associated WGSL type name.
        /// </summary>
        public string this[TypeNode typeNode]
        {
            get
            {
                // CRITICAL FIX: For Float64/Int64 primitives, always compute the type dynamically
                // to respect the current emulation flag state, not the cached value from construction.
                if (typeNode is PrimitiveType primitiveType)
                {
                    var basicType = primitiveType.BasicValueType;
                    if (basicType == BasicValueType.Float16 ||
                        basicType == BasicValueType.Float64 ||
                        basicType == BasicValueType.Int64)
                    {
                        // Return dynamic value based on current flags (f16 capability, emulation)
                        return GetBasicValueType(basicType);
                    }
                }

                using var readWriteScope = readerWriterLock.EnterUpgradeableReadScope();
                if (mapping.TryGetValue(typeNode, out string? typeName))
                    return typeName;

                using var writeScope = readWriteScope.EnterWriteScope();
                return GetOrCreateType(typeNode);
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Returns the WGSL type name for a basic value type. 64-bit types use the emulated aliases
        /// (<c>emu_i64</c>, <c>emu_f64</c>) when emulation is on for this kernel; sub-word integers widen to
        /// <c>i32</c>; bf16/FP8/FP4 (and f16 without <c>shader-f16</c>) are held as <c>f32</c>.
        /// </summary>
        /// <param name="type">The basic value type.</param>
        /// <returns>The WGSL type name, or null for an unmapped type.</returns>
        public string GetBasicValueType(BasicValueType type)
        {
            // Use per-kernel overrides if set, otherwise fall back to global options
            var useI64Emu = KernelUsesI64 ?? Backend.EnableI64Emulation;
            var useF64Emu = KernelUsesF64 ?? Backend.EnableF64Emulation;
            return type switch
            {
                BasicValueType.Int1 => "bool",
                BasicValueType.Int8 => "i32", // WGSL doesn't have i8, promote to i32
                BasicValueType.Int16 => "i32", // WGSL doesn't have i16, promote to i32
                BasicValueType.Int32 => "i32",
                BasicValueType.Int64 => useI64Emu ? "emu_i64" : "i32",
                BasicValueType.Float16 => Backend.HasShaderF16 ? "f16" : "f32", // Native f16 when shader-f16 enabled
                BasicValueType.BFloat16 => "f32", // bfloat16 always emulated (no native WGSL bf16); value held as f32
                BasicValueType.Float8E4M3 => "f32", // FP8 always emulated; value held as f32
                BasicValueType.Float8E5M2 => "f32",
                BasicValueType.Float4E2M1 => "f32", // FP4 always emulated; value held as f32
                BasicValueType.QInt4 => "i32", // packed signed 4-bit; the nibble load sign-extends to i32
                BasicValueType.Float32 => "f32",
                BasicValueType.Float64 => useF64Emu ? "emu_f64" : "f32",
                _ => null
            };
        }

        /// <summary>
        /// Returns the WGSL type name for an arithmetic basic value type. Unsigned types map to <c>u32</c> (or
        /// <c>emu_u64</c>); 64-bit types use the emulated aliases when emulation is on; sub-word types widen to
        /// 32 bits; bf16/FP8/FP4 (and f16 without <c>shader-f16</c>) are held as <c>f32</c>.
        /// </summary>
        /// <param name="type">The arithmetic basic value type.</param>
        /// <returns>The WGSL type name, or null for an unmapped type.</returns>
        public string GetBasicValueType(ArithmeticBasicValueType type)
        {
            // Use per-kernel overrides if set, otherwise fall back to global options
            var useI64Emu = KernelUsesI64 ?? Backend.EnableI64Emulation;
            var useF64Emu = KernelUsesF64 ?? Backend.EnableF64Emulation;
            return type switch
            {
                ArithmeticBasicValueType.UInt1 => "bool",
                ArithmeticBasicValueType.Int8 => "i32",
                ArithmeticBasicValueType.Int16 => "i32",
                ArithmeticBasicValueType.Int32 => "i32",
                ArithmeticBasicValueType.Int64 => useI64Emu ? "emu_i64" : "i32",
                ArithmeticBasicValueType.UInt8 => "u32",
                ArithmeticBasicValueType.UInt16 => "u32",
                ArithmeticBasicValueType.UInt32 => "u32",
                ArithmeticBasicValueType.UInt64 => useI64Emu ? "emu_u64" : "u32",
                ArithmeticBasicValueType.Float16 => Backend.HasShaderF16 ? "f16" : "f32",
                ArithmeticBasicValueType.BFloat16 => "f32", // bfloat16 always emulated; value held as f32
                ArithmeticBasicValueType.Float8E4M3 => "f32", // FP8 always emulated; value held as f32
                ArithmeticBasicValueType.Float8E5M2 => "f32",
                ArithmeticBasicValueType.Float4E2M1 => "f32", // FP4 always emulated; value held as f32
                ArithmeticBasicValueType.QInt4 => "i32", // packed signed 4-bit; sign-extended to i32
                ArithmeticBasicValueType.QUInt4 => "u32", // packed unsigned 4-bit; zero-extended to u32
                ArithmeticBasicValueType.Float32 => "f32",
                ArithmeticBasicValueType.Float64 => useF64Emu ? "emu_f64" : "f32",
                _ => null
            };
        }

        /// <summary>
        /// Forces a 16-byte 4×f32 struct element type to map to WGSL <c>vec4&lt;f32&gt;</c> so an
        /// <c>AsAligned16()</c>'d view of it binds as <c>array&lt;vec4&lt;f32&gt;&gt;</c> (one
        /// 128-bit load). MUST be called before any type access (i.e. before the code generators
        /// run - see <see cref="WebGPUBackend"/>'s AsAligned scan in CreateKernelBuilder) so the
        /// mapping is consistent across binding, element load, and struct construction.
        /// </summary>
        public void ForceVec4Element(StructureType structType, string scalar = "f32")
        {
            readerWriterLock.EnterWriteLock();
            try
            {
                vec4Structs.Add(structType);
                mapping[structType] = "vec4<" + scalar + ">";
            }
            finally
            {
                readerWriterLock.ExitWriteLock();
            }
        }

        /// <summary>
        /// True if the given type was forced to <c>vec4&lt;f32&gt;</c> by
        /// <see cref="ForceVec4Element"/>. Used by GetField/SetField to swizzle field_0..3 to
        /// .x/.y/.z/.w. The set is populated single-threaded before parallel codegen, so a plain
        /// read is safe here.
        /// </summary>
        public bool IsVec4Element(TypeNode type) => vec4Structs.Contains(type);

        /// <summary>
        /// Shared (workgroup) allocations that a kernel views both as 32-bit scalars and as a 16-byte 4-lane struct
        /// (<c>SharedMemory.Allocate&lt;float&gt;(n).Cast&lt;F4&gt;()</c>, or the reverse), with their lane scalar
        /// (f32 / i32 / u32). Such an array is declared <c>array&lt;vec4&lt;S&gt;, ceil(n/4)&gt;</c> (see
        /// <see cref="SharedMemoryResolver"/>): a 4-lane element is one vec4 (a single 16-byte workgroup load or
        /// store), a scalar element <c>i</c> is the lane reference <c>s[i &gt;&gt; 2][i &amp; 3]</c>. Populated with
        /// <see cref="ForceVec4Element"/> by <see cref="WebGPUBackend"/> before any code generator runs.
        /// </summary>
        private readonly Dictionary<global::ILGPU.IR.Values.Alloca, string> vec4SharedAllocas = new();

        /// <summary>Marks <paramref name="alloca"/> as a vec4-packed shared array of lane type <paramref name="scalar"/>.</summary>
        public void MarkVec4SharedAlloca(global::ILGPU.IR.Values.Alloca alloca, string scalar)
        {
            readerWriterLock.EnterWriteLock();
            try { vec4SharedAllocas[alloca] = scalar; }
            finally { readerWriterLock.ExitWriteLock(); }
        }

        private readonly Dictionary<global::ILGPU.IR.Values.Alloca, string> laneWrittenSharedAllocas = new();

        /// <summary>Marks <paramref name="alloca"/> as a shared allocation the kernel stores single 32-bit lanes into (a scalar
        /// store, or a field store into a 16-byte element): such an array cannot be a workgroup vec4 array (WGSL 8.5.1.3,
        /// WebGPUBackend.ScalarBackedVec4Shared).</summary>
        public void MarkLaneWrittenSharedAlloca(global::ILGPU.IR.Values.Alloca alloca, string why)
        {
            readerWriterLock.EnterWriteLock();
            try { laneWrittenSharedAllocas.TryAdd(alloca, why); }
            finally { readerWriterLock.ExitWriteLock(); }
        }

        /// <summary>Why <paramref name="alloca"/> counts as lane written (the first lane store the scan found), for the WGSL
        /// comment on its declaration.</summary>
        public string LaneWriteReason(global::ILGPU.IR.Values.Alloca alloca) =>
            laneWrittenSharedAllocas.TryGetValue(alloca, out var why) ? why
            : untracedSharedLaneStore ? untracedReason : "";

        private string untracedReason = "";

        /// <summary>True when the kernel stores single lanes into <paramref name="alloca"/> (see <see cref="MarkLaneWrittenSharedAlloca"/>),
        /// or into shared memory the scan could not trace to its allocation (then every allocation counts).</summary>
        public bool IsLaneWrittenSharedAlloca(global::ILGPU.IR.Values.Alloca alloca) =>
            untracedSharedLaneStore || laneWrittenSharedAllocas.ContainsKey(alloca);

        private volatile bool untracedSharedLaneStore;

        /// <summary>A single-lane store into shared memory whose allocation the scan cannot see (a view passed to a helper
        /// function, a phi of views): every shared allocation of the kernel is then treated as lane written.</summary>
        public void MarkUntracedSharedLaneStore(string why)
        {
            if (!untracedSharedLaneStore) untracedReason = why;
            untracedSharedLaneStore = true;
        }

        /// <summary>The vec4-packed shared allocations and their lane scalar (see <see cref="MarkVec4SharedAlloca"/>).</summary>
        public IReadOnlyDictionary<global::ILGPU.IR.Values.Alloca, string> Vec4SharedAllocas => vec4SharedAllocas;

        private string GetOrCreateType(TypeNode typeNode)
        {
            if (mapping.TryGetValue(typeNode, out string? name))
                return name;

            if (typeNode is PointerType pointerType)
            {
                // In WGSL, pointers are explicit: ptr<storage_class, element_type [, access_mode]>
                var storageClass = pointerType.AddressSpace switch
                {
                    MemoryAddressSpace.Global => "storage",
                    MemoryAddressSpace.Shared => "workgroup",
                    _ => "function"
                };

                var elementType = this[pointerType.ElementType];

                if (storageClass == "storage")
                    name = $"ptr<{storageClass}, {elementType}, read_write>";
                else
                    name = $"ptr<{storageClass}, {elementType}>";
            }
            else if (typeNode is StructureType structureType)
            {
                var typeNameStr = structureType.ToString();
                if (typeNameStr.Contains("Index1D") || typeNameStr.Contains("LongIndex1D"))
                {
                    name = "i32";
                }
                else if (typeNameStr.Contains("Index2D") || typeNameStr.Contains("LongIndex2D"))
                {
                    name = "vec2<i32>";
                }
                else if (typeNameStr.Contains("Index3D") || typeNameStr.Contains("LongIndex3D"))
                {
                    name = "vec3<i32>";
                }
                else
                {
                    name = "struct_" + typeNode.Id;
                }
            }
            else if (typeNode is PaddingType paddingType)
                name = this[paddingType.PrimitiveType];
            else if (typeNode is PrimitiveType primitiveType)
            {
                // Try to resolve primitive type logic again if missing from map
                name = GetBasicValueType(primitiveType.BasicValueType);
                if (name == null) name = "u32"; // Actual fallback for unknown primitives
            }
            else if (typeNode is ViewType viewType)
            {
                name = this[viewType.ElementType];
            }
            else
            {
                name = "u32"; // Fallback for unknown node types
            }

            mapping[typeNode] = name;
            return name;
        }

        /// <summary>
        /// Writes a WGSL <c>struct</c> definition (fields <c>field_0</c>, <c>field_1</c>, ...) for every mapped
        /// structure type that is not a built-in WGSL type, including struct types first registered while
        /// emitting other definitions.
        /// </summary>
        /// <param name="builder">The target builder.</param>
        public void GenerateTypeDefinitions(StringBuilder builder)
        {
            // Emit struct definitions.
            //
            // CONCURRENT-MODIFICATION FIX 2026-05-04: `this[fieldType]` (the indexer)
            // can REGISTER a new type in `mapping` (see line 207). Iterating `mapping`
            // directly while the indexer mutates it throws
            // `InvalidOperationException: InvalidOperation_EnumFailedVersion`.
            // Surfaced by `Tests23_MinimalShortIntBodyStruct_IntOnly` on WebGPU when
            // a struct field's type wasn't pre-registered before this method ran.
            // Snapshot the entries first so subsequent indexer calls can grow the
            // dictionary without invalidating the enumerator. Outer-loop must also
            // re-iterate if any new struct types were added by recursive emission;
            // we drain via a worklist so all transitively-referenced struct types
            // get definitions emitted.
            var emitted = new HashSet<TypeNode>();
            while (true)
            {
                var snapshot = mapping.ToList();
                bool emittedAny = false;
                foreach (var kvp in snapshot)
                {
                    if (emitted.Contains(kvp.Key)) continue;
                    if (kvp.Key is StructureType structType)
                    {
                        // Skip if mapped to a built-in WGSL type
                        if (kvp.Value == "i32" ||
                            kvp.Value == "u32" ||
                            kvp.Value == "f32" ||
                            kvp.Value == "f16" ||
                            kvp.Value == "bool" ||
                            kvp.Value.StartsWith("vec", StringComparison.Ordinal) ||
                            kvp.Value.StartsWith("mat", StringComparison.Ordinal) ||
                            kvp.Value.StartsWith("ptr<", StringComparison.Ordinal))
                        {
                            emitted.Add(kvp.Key);
                            continue;
                        }

                        builder.AppendLine($"struct {kvp.Value} {{");
                        int fieldIdx = 0;
                        foreach (var fieldType in structType.Fields)
                        {
                            // The indexer may add `fieldType` to `mapping` if not present;
                            // safe under our snapshot+drain pattern.
                            builder.AppendLine($"    field_{fieldIdx} : {this[fieldType]},");
                            fieldIdx++;
                        }
                        builder.AppendLine("};");
                        builder.AppendLine();
                        emitted.Add(kvp.Key);
                        emittedAny = true;
                    }
                    else
                    {
                        emitted.Add(kvp.Key);
                    }
                }
                // If the snapshot was complete (no new entries appeared while we emitted),
                // we're done. Otherwise loop and emit any structs that were lazily added.
                if (!emittedAny || mapping.Count == snapshot.Count) break;
            }
        }

        #endregion

        /// <summary>Disposes the type map's reader/writer lock.</summary>
        /// <param name="disposing">True when disposing managed resources.</param>
        protected override void Dispose(bool disposing)
        {
            readerWriterLock.Dispose();
            base.Dispose(disposing);
        }
    }
}
