// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLTypeGenerator.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.IR.Types;
using ILGPU.Runtime.OpenCL;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Text;
using System.Threading;

namespace ILGPU.Backends.OpenCL
{
    /// <summary>
    /// An abstract type generator that can emit type declarations and definitions.
    /// </summary>
    public interface ICLTypeGenerator
    {
        /// <summary>
        /// Generate all forward type declarations.
        /// </summary>
        /// <param name="builder">The target builder.</param>
        void GenerateTypeDeclarations(StringBuilder builder);

        /// <summary>
        /// Generate all type definitions.
        /// </summary>
        /// <param name="builder">The target builder.</param>
        void GenerateTypeDefinitions(StringBuilder builder);
    }

    /// <summary>
    /// Generates internal OpenCL type structures that are used inside kernels.
    /// </summary>
    public sealed class CLTypeGenerator : DisposeBase, ICLTypeGenerator
    {
        #region Constants

        /// <summary>
        /// The string format of a single structure-like type.
        /// </summary>
        private const string TypeNameFormat = "type_{0}";

        /// <summary>
        /// The string format of a single structure field.
        /// </summary>
        private const string FieldNameFormat = "field_{0}";

        #endregion

        #region Static

        /// <summary>
        /// Maps basic value types to OpenCL language types.
        /// </summary>
        private static readonly ImmutableArray<string> BasicTypeMapping =
            ImmutableArray.Create(
                string.Empty,
                "bool",
                "char",
                "short",
                "int",
                "long",
                "half",
                "float",
                "double",
                "float", // BFloat16 (ordinal 9) - emulated as float on OpenCL (no native cl bf16)
                "float", // Float8E4M3 (ordinal 10) - emulated as float on OpenCL
                "float", // Float8E5M2 (ordinal 11) - emulated as float on OpenCL
                "float", // Float4E2M1 (ordinal 12) - emulated as float on OpenCL
                "int"); // Int4 (ordinal 13) - 4-bit int held in an i32 register; packed nibble
                        // load/store does the addressing (signedness via ArithmeticBasicValueType)

        /// <summary>
        /// Maps arithmetic-basic value types to OpenCL language types.
        /// </summary>
        private static readonly ImmutableArray<string> ArtihmeticTypeMapping =
            ImmutableArray.Create(
                string.Empty,
                "bool",
                "char",
                "short",
                "int",
                "long",
                "half",
                "float",
                "double",
                "uchar",
                "ushort",
                "uint",
                "ulong",
                "float", // BFloat16 (ordinal 13) - emulated as float on OpenCL
                "float", // Float8E4M3 (ordinal 14) - emulated as float on OpenCL
                "float", // Float8E5M2 (ordinal 15) - emulated as float on OpenCL
                "float", // Float4E2M1 (ordinal 16) - emulated as float on OpenCL
                "int", // Int4 (ordinal 17) - signed 4-bit in an i32 register
                "uint"); // UInt4 (ordinal 18) - unsigned 4-bit in a u32 register

        /// <summary>
        /// Maps arithmetic-basic value types to atomic OpenCL language types.
        /// </summary>
        private static readonly ImmutableArray<string?> AtomicTypeMapping =
            ImmutableArray.Create(
                string.Empty,
                null,
                null,
                null,
                "atomic_int",
                "atomic_long",
                null,
                null,
                null,
                null,
                null,
                "atomic_uint",
                "atomic_ulong",
                null, // BFloat16 (ordinal 13) - no bf16 atomics
                null, // Float8E4M3 (ordinal 14) - no fp8 atomics
                null, // Float8E5M2 (ordinal 15) - no fp8 atomics
                null, // Float4E2M1 (ordinal 16) - no fp4 atomics
                null, // Int4 (ordinal 17) - no 4-bit atomics
                null); // UInt4 (ordinal 18) - no 4-bit atomics

        /// <summary>
        /// Resolves the given basic-value type to an OpenCL type name.
        /// </summary>
        /// <param name="basicValueType">The basic-value type to resolve.</param>
        /// <returns>The resolved OpenCL type name.</returns>
        public string GetBasicValueType(BasicValueType basicValueType) =>
            basicValueType == BasicValueType.Float16 && !Capabilities.Float16Native
            ? "float" // Emulate: promote Half to float when cl_khr_fp16 unavailable
            : basicValueType == BasicValueType.Float64 && !Capabilities.Float64
                ? throw CLCapabilityContext.GetNotSupportedFloat64Exception()
                : BasicTypeMapping[(int)basicValueType];

        /// <summary>
        /// Resolves the given basic-value type to an OpenCL type name.
        /// </summary>
        /// <param name="basicValueType">The basic-value type to resolve.</param>
        /// <returns>The resolved OpenCL type name.</returns>
        public string GetBasicValueType(ArithmeticBasicValueType basicValueType) =>
            basicValueType == ArithmeticBasicValueType.Float16 && !Capabilities.Float16Native
            ? "float" // Emulate: promote Half to float when cl_khr_fp16 unavailable
            : basicValueType == ArithmeticBasicValueType.Float64 && !Capabilities.Float64
                ? throw CLCapabilityContext.GetNotSupportedFloat64Exception()
                : ArtihmeticTypeMapping[(int)basicValueType];

        /// <summary>
        /// Resolves the given basic-value type to an atomic OpenCL type name.
        /// </summary>
        /// <param name="basicValueType">The basic-value type to resolve.</param>
        /// <returns>The resolved atomic OpenCL type name.</returns>
        public string? GetAtomicType(ArithmeticBasicValueType basicValueType) =>
            basicValueType == ArithmeticBasicValueType.Float16 && !Capabilities.Float16Native
            ? null // No atomic support for emulated Half
            : basicValueType == ArithmeticBasicValueType.Float64 && !Capabilities.Float64
                ? throw CLCapabilityContext.GetNotSupportedFloat64Exception()
                : AtomicTypeMapping[(int)basicValueType];

        /// <summary>
        /// Resolves a unique type name for the given node.
        /// </summary>
        /// <param name="typeNode">The type node.</param>
        /// <returns>The unique type name.</returns>
        public static string GetTypeName(TypeNode typeNode) =>
            string.Format(
                TypeNameFormat,
                NodeNames.GetSuffix(typeNode.Id));

        /// <summary>
        /// Resolves a unique field name for the field index.
        /// </summary>
        /// <param name="fieldIndex">The field index.</param>
        /// <returns>The unique field name.</returns>
        public static string GetFieldName(int fieldIndex) =>
            string.Format(FieldNameFormat, fieldIndex.ToString());

        #endregion

        #region Instance

        private readonly ReaderWriterLockSlim readerWriterLock =
            new ReaderWriterLockSlim(LockRecursionPolicy.SupportsRecursion);
        private readonly Dictionary<TypeNode, string> mapping =
            new Dictionary<TypeNode, string>();

        /// <summary>
        /// Constructs a new type generator and defines all required types
        /// in OpenCL during construction.
        /// </summary>
        /// <param name="typeContext">The associated type context.</param>
        /// <param name="capabilities">The supported capabilities.</param>
        internal CLTypeGenerator(
            IRTypeContext typeContext,
            CLCapabilityContext capabilities)
        {
            TypeContext = typeContext;
            Capabilities = capabilities;

            // Declare primitive types
            mapping[typeContext.VoidType] = "void";
            mapping[typeContext.StringType] = "__constant char*";

            foreach (var basicValueType in IRTypeContext.BasicValueTypes)
            {
                if (basicValueType == BasicValueType.Float64
                    && TypeContext.MathMode == MathMode.Fast32BitOnly)
                {
                    continue;
                }
                else if (basicValueType == BasicValueType.Float16
                    && !capabilities.Float16)
                {
                    continue;
                }
                else if (basicValueType == BasicValueType.Float64
                    && !capabilities.Float64)
                {
                    continue;
                }

                var primitiveType = typeContext.GetPrimitiveType(basicValueType);
                mapping[primitiveType] = GetBasicValueType(basicValueType);
            }
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the underlying type context.
        /// </summary>
        public IRTypeContext TypeContext { get; }

        /// <summary>
        /// Returns the supported capabilities.
        /// </summary>
        public CLCapabilityContext Capabilities { get; }

        /// <summary>
        /// Returns the associated OpenCL type name.
        /// </summary>
        /// <param name="typeNode">The internal IR type node.</param>
        /// <returns>The resolved OpenCL type name.</returns>
        public string this[TypeNode typeNode]
        {
            get
            {
                // Synchronize all accesses below using a read/write scope
                using var readWriteScope = readerWriterLock.EnterUpgradeableReadScope();

                if (mapping.TryGetValue(typeNode, out string? typeName))
                    return typeName;

                // Synchronize all accesses below using a write scope
                using var writeScope = readWriteScope.EnterWriteScope();

                return GetOrCreateType(typeNode);
            }
        }

        /// <summary>
        /// Returns the associated OpenCL type name.
        /// </summary>
        /// <param name="type">The managed type to use.</param>
        /// <returns>The resolved OpenCL type name.</returns>
        public string this[Type type] => this[TypeContext.CreateType(type)];

        #endregion

        #region Methods

        /// <summary>
        /// Gets or creates the given type in OpenCL.
        /// </summary>
        /// <param name="typeNode">The type to declare.</param>
        /// <returns>The declared type name.</returns>
        private string GetOrCreateType(TypeNode typeNode)
        {
            Debug.Assert(!(typeNode is ViewType), "Invalid view type");
            if (mapping.TryGetValue(typeNode, out string? clName))
                return clName;

            if (typeNode is PointerType pointerType)
            {
                // Make sure the element type is known
                GetOrCreateType(pointerType.ElementType);
                clName = GetTypeName(typeNode);
            }
            else if (typeNode is StructureType structureType)
            {
                // Make sure all field types are known
                foreach (var fieldType in structureType.Fields)
                    GetOrCreateType(fieldType);

                clName = CLInstructions.StructTypePrefix + " " + GetTypeName(typeNode);
            }
            else if (typeNode is PaddingType paddingType)
            {
                clName = GetOrCreateType(paddingType.PrimitiveType);
            }
            else if (typeNode is PrimitiveType primitiveType16
                && primitiveType16.BasicValueType == BasicValueType.Float16
                && !Capabilities.Float16Native)
            {
                // Emulate: treat Half as float when cl_khr_fp16 unavailable
                clName = "float";
            }
            else if (typeNode is PrimitiveType primitiveType64
                && primitiveType64.BasicValueType == BasicValueType.Float64
                && !Capabilities.Float64)
            {
                throw CLCapabilityContext.GetNotSupportedFloat64Exception();
            }
            else
            {
                // Must be a not supported view type
                throw new InvalidCodeGenerationException();
            }

            // Store generated type name
            mapping[typeNode] = clName;
            return clName;
        }

        /// <summary>
        /// Generate all forward type declarations.
        /// </summary>
        /// <param name="builder">The target builder.</param>
        /// <remarks>
        /// Memory can be seen as several types (<c>view.Cast</c>, pointers, spans), of which
        /// one is written and another one read. C forbids that for all types but bytes, and
        /// compilers used the old value. So all pointers point to types that may share their
        /// memory with others.
        /// </remarks>
        public void GenerateTypeDeclarations(StringBuilder builder)
        {
            var memoryTypes = new Dictionary<string, string>();
            foreach (var entry in mapping)
            {
                switch (entry.Key)
                {
                    case PointerType pointerType:
                        var elementType = pointerType.ElementType;
                        string elementName = GetElementStorageType(elementType);
                        if (!elementType.IsVoidType)
                        {
                            if (!memoryTypes.TryGetValue(elementName, out string? name))
                            {
                                name = $"memory_{memoryTypes.Count}";
                                memoryTypes.Add(elementName, name);
                                builder.Append(CLInstructions.TypeDefStatement);
                                builder.Append(' ');
                                builder.Append(elementName);
                                builder.Append(" __attribute__((__may_alias__)) ");
                                builder.Append(name);
                                builder.AppendLine(";");
                            }
                            elementName = name;
                        }
                        builder.Append(
                            CLInstructions.TypeDefStatement);
                        builder.Append(' ');
                        builder.Append(
                            CLInstructions.GetAddressSpacePrefix(
                                pointerType.AddressSpace));
                        builder.Append(' ');
                        builder.Append(elementName);
                        builder.Append(CLInstructions.DereferenceOperation);
                        builder.Append(' ');
                        builder.Append(entry.Value);
                        builder.AppendLine(";");
                        break;
                    case StructureType _:
                        builder.Append(entry.Value);
                        builder.AppendLine(";");
                        break;
                }
            }
            builder.AppendLine();
        }

        /// <summary>
        /// The type an element in memory is declared with. The small floats without a type
        /// in OpenCL compute as <c>float</c> but have 1 or 2 bytes in memory, and so do the
        /// 4-bit numbers, two of which share a byte. The code generator converts where an
        /// element is loaded or stored.
        /// </summary>
        private string GetElementStorageType(TypeNode elementType) =>
            elementType is PrimitiveType primitiveType
            ? primitiveType.BasicValueType switch
            {
                BasicValueType.BFloat16 => "ushort",
                BasicValueType.Float8E4M3 => "uchar",
                BasicValueType.Float8E5M2 => "uchar",
                BasicValueType.Float4E2M1 => "uchar",
                BasicValueType.QInt4 => "uchar",
                _ => mapping[elementType],
            }
            : mapping[elementType];

        /// <summary>
        /// Generate all type definitions.
        /// </summary>
        /// <param name="builder">The target builder.</param>
        public void GenerateTypeDefinitions(StringBuilder builder)
        {
            foreach (var entry in mapping)
            {
                if (!(entry.Key is StructureType structureType))
                    continue;

                GenerateStructureDefinition(
                    structureType,
                    entry.Value,
                    builder);
            }

            builder.AppendLine();
        }

        /// <summary>
        /// The type a structure field is declared with. The small floats OpenCL has no type
        /// for compute as <c>float</c> but have 1 or 2 bytes in a structure, as on the host:
        /// declared as float they moved every field behind them. The code generator converts
        /// where a field is read or written (CLCodeGenerator.TryGetSubWordFloatHelpers).
        /// </summary>
        private string GetFieldStorageType(TypeNode fieldType) =>
            fieldType is PrimitiveType primitiveType
            ? primitiveType.BasicValueType switch
            {
                BasicValueType.Float16 when !Capabilities.Float16Native => "ushort",
                BasicValueType.BFloat16 => "ushort",
                BasicValueType.Float8E4M3 => "uchar",
                BasicValueType.Float8E5M2 => "uchar",
                BasicValueType.Float4E2M1 => "uchar",
                _ => mapping[fieldType],
            }
            : mapping[fieldType];

        /// <summary>
        /// Generates a new structure definition in OpenCL format.
        /// </summary>
        /// <param name="structureType">The structure type.</param>
        /// <param name="typeName">The type name.</param>
        /// <param name="builder">The target builder to write to.</param>
        public void GenerateStructureDefinition(
            StructureType structureType,
            string typeName,
            StringBuilder builder)
        {
            int paddingCounter = 0;

            builder.AppendLine(typeName);
            builder.AppendLine("{");
            foreach (var (access, _, padding) in structureType.Offsets)
            {
                // Append padding information
                if (padding > 0)
                {
                    builder.Append('\t');
                    builder.Append(GetBasicValueType(ArithmeticBasicValueType.Int8));
                    builder.Append(' ');
                    builder.Append("__padding");
                    builder.Append(++paddingCounter);
                    builder.Append('[');
                    builder.Append(padding);
                    builder.AppendLine("];");
                }

                builder.Append('\t');
                builder.Append(GetFieldStorageType(structureType[access]));
                builder.Append(' ');
                builder.Append(GetFieldName(access.Index));
                builder.AppendLine(";");

            }
            builder.AppendLine("};");
        }

        #endregion

        #region IDisposable

        /// <summary cref="DisposeBase.Dispose(bool)"/>
        protected override void Dispose(bool disposing)
        {
            readerWriterLock.Dispose();
            base.Dispose(disposing);
        }

        #endregion
    }
}
