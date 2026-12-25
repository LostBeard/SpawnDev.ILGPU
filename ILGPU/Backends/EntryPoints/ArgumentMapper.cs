// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: ArgumentMapper.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends.IL;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using ILGPU.Resources;
using ILGPU.Runtime;
using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace ILGPU.Backends.EntryPoints
{
    /// <summary>
    /// Maps kernel arguments to a compatible representation that
    /// can be accessed by the native kernel.
    /// </summary>
    /// <remarks>Members of this class are not thread safe.</remarks>
    public abstract class ArgumentMapper : ICache
    {
        #region Constants

        /// <summary>
        /// The intrinsic kernel length parameter field name.
        /// </summary>
        private const string KernelLengthField = "KernelLength";

        #endregion

        #region Nested Types

        /// <summary>
        /// An emission source.
        /// </summary>
        protected interface IRawValueSource
        {
            /// <summary>
            /// Emits a load command.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <param name="emitter">The current emitter.</param>
            void EmitLoadSource<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter;
        }

        /// <summary>
        /// An emission source.
        /// </summary>
        protected interface ISource : IRawValueSource
        {
            /// <summary>
            /// Returns the source type.
            /// </summary>
            Type SourceType { get; }

            /// <summary>
            /// Emits a load command that loads a reference to the underlying data.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <param name="emitter">The current emitter.</param>
            void EmitLoadSourceAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter;
        }

        /// <summary>
        /// An emission target.
        /// </summary>
        protected interface ITarget
        {
            /// <summary>
            /// Returns the target type.
            /// </summary>
            Type TargetType { get; }

            /// <summary>
            /// Emits a target command.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <param name="emitter">The current emitter.</param>
            void EmitLoadTargetAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter;

            /// <summary>
            /// Emits a target command.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <typeparam name="TSource">The source value.</typeparam>
            /// <param name="emitter">The current emitter.</param>
            /// <param name="source">The source value.</param>
            void EmitStoreTarget<TILEmitter, TSource>(
                in TILEmitter emitter,
                in TSource source)
                where TILEmitter : struct, IILEmitter
                where TSource : struct, IRawValueSource;
        }

        /// <summary>
        /// A structure source.
        /// </summary>
        /// <typeparam name="TParentTarget">The parent source type.</typeparam>
        protected readonly struct StructureTarget<TParentTarget> : ITarget
            where TParentTarget : struct, ITarget
        {
            /// <summary>
            /// Constructs a new structure target.
            /// </summary>
            /// <param name="parentTarget">The parent target.</param>
            /// <param name="targetField">The target field.</param>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public StructureTarget(in TParentTarget parentTarget, FieldInfo targetField)
            {
                ParentTarget = parentTarget;
                TargetField = targetField;
            }

            /// <summary cref="ITarget.TargetType"/>
            public Type TargetType => TargetField.FieldType;

            /// <summary>
            /// Returns the parent target.
            /// </summary>
            public TParentTarget ParentTarget { get; }

            /// <summary>
            /// Returns the target field.
            /// </summary>
            public FieldInfo TargetField { get; }

            /// <summary>
            /// Emits a target field address.
            /// </summary>
            public readonly void EmitLoadTargetAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                ParentTarget.EmitLoadTargetAddress(emitter);
                emitter.Emit(OpCodes.Ldflda, TargetField);
            }

            /// <summary>
            /// Emits a store field address.
            /// </summary>
            public readonly void EmitStoreTarget<TILEmitter, TSource>(
                in TILEmitter emitter,
                in TSource source)
                where TILEmitter : struct, IILEmitter
                where TSource : struct, IRawValueSource
            {
                ParentTarget.EmitLoadTargetAddress(emitter);
                source.EmitLoadSource(emitter);
                emitter.Emit(OpCodes.Stfld, TargetField);
            }
        }

        /// <summary>
        /// A <see cref="ILLocal"/> target.
        /// </summary>
        protected readonly struct LocalTarget : ITarget
        {
            /// <summary>
            /// Constructs a new local target.
            /// </summary>
            /// <param name="local">The current local.</param>
            public LocalTarget(ILLocal local)
            {
                Local = local;
            }

            /// <summary cref="ITarget.TargetType"/>
            public Type TargetType => Local.VariableType;

            /// <summary>
            /// Returns the associated local variable.
            /// </summary>
            public ILLocal Local { get; }

            /// <summary>
            /// Emits a target field address.
            /// </summary>
            public readonly void EmitLoadTargetAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter =>
                emitter.Emit(LocalOperation.LoadAddress, Local);

            /// <summary>
            /// Emits a store local.
            /// </summary>
            public readonly void EmitStoreTarget<TILEmitter, TSource>(
                in TILEmitter emitter,
                in TSource source)
                where TILEmitter : struct, IILEmitter
                where TSource : struct, IRawValueSource
            {
                source.EmitLoadSource(emitter);
                emitter.Emit(LocalOperation.Store, Local);
            }
        }

        /// <summary>
        /// An argument source.
        /// </summary>
        protected readonly struct ArgumentSource : ISource
        {
            /// <summary>
            /// Constructs a new argument source.
            /// </summary>
            /// <param name="type">The argument type.</param>
            /// <param name="argumentIndex">The argument index.</param>
            public ArgumentSource(Type type, int argumentIndex)
            {
                SourceType = type;
                ArgumentIndex = argumentIndex;
            }

            /// <summary cref="ISource.SourceType"/>
            public Type SourceType { get; }

            /// <summary>
            /// Returns the argument index.
            /// </summary>
            public int ArgumentIndex { get; }

            /// <summary>
            /// Emits the address of an argument.
            /// </summary>
            public readonly void EmitLoadSourceAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter =>
                emitter.Emit(ArgumentOperation.LoadAddress, ArgumentIndex);

            /// <summary>
            /// Emits the value of an argument.
            /// </summary>
            public readonly void EmitLoadSource<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter =>
                emitter.Emit(ArgumentOperation.Load, ArgumentIndex);
        }

        /// <summary>
        /// A <see cref="ILLocal"/> source.
        /// </summary>
        protected readonly struct LocalSource : ISource
        {
            /// <summary>
            /// Constructs a new local source.
            /// </summary>
            /// <param name="local">The current local.</param>
            public LocalSource(ILLocal local)
            {
                Local = local;
            }

            /// <summary cref="ISource.SourceType"/>
            public Type SourceType => Local.VariableType;

            /// <summary>
            /// Returns the associated local variable.
            /// </summary>
            public ILLocal Local { get; }

            /// <summary>
            /// Emits the address of a local variable.
            /// </summary>
            public readonly void EmitLoadSourceAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter =>
                emitter.Emit(LocalOperation.LoadAddress, Local);

            /// <summary>
            /// Emits the value of a local variable.
            /// </summary>
            public readonly void EmitLoadSource<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter =>
                emitter.Emit(LocalOperation.Load, Local);
        }

        /// <summary>
        /// A structure source.
        /// </summary>
        /// <typeparam name="TParentSource">The parent source type.</typeparam>
        protected readonly struct StructureSource<TParentSource> : ISource
            where TParentSource : struct, ISource
        {
            /// <summary>
            /// Construct a new structure source.
            /// </summary>
            /// <param name="parentSource">The parent source.</param>
            /// <param name="sourceField">The source field.</param>
            public StructureSource(in TParentSource parentSource, FieldInfo sourceField)
            {
                ParentSource = parentSource;
                SourceField = sourceField;
            }

            /// <summary cref="ISource.SourceType"/>
            public Type SourceType => SourceField.FieldType;

            /// <summary>
            /// Returns the parent source.
            /// </summary>
            public TParentSource ParentSource { get; }

            /// <summary>
            /// Returns the source field.
            /// </summary>
            public FieldInfo SourceField { get; }

            /// <summary>
            /// Emits the address of a structure field.
            /// </summary>
            public readonly void EmitLoadSourceAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                ParentSource.EmitLoadSourceAddress(emitter);
                emitter.Emit(OpCodes.Ldflda, SourceField);
            }

            /// <summary>
            /// Emits the value of a structure field.
            /// </summary>
            public readonly void EmitLoadSource<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                ParentSource.EmitLoadSource(emitter);
                emitter.Emit(OpCodes.Ldfld, SourceField);
            }
        }

        // FieldPathSource / FieldPathTarget replace StructureSource<StructureSource<...>> nesting in the recursive struct
        // walk (MapStructFields / MapPathInstance). The nested form made every level of struct nesting a new generic
        // instantiation of MapInstance: unbounded polymorphic recursion that a browser AOT build (mono, WasmDedup) cannot
        // bound statically, so it expanded every root combination to mono's generic depth cap (~31) and spent most of the
        // dedup pass (~73 of ~91 min for the ML demo) normalising those wrapper signatures (Bones' mono-aot-cross profile,
        // 2026-11-18). With the path in an array, the walk's instantiations are fixed per root source / target type. The
        // emitted IL is the same: the root, then one ldflda / ldfld per path field, stfld on the last for a store.

        /// <summary>
        /// A field of a structure reached from a root source through a path of fields.
        /// </summary>
        /// <typeparam name="TRoot">The root source type.</typeparam>
        protected readonly struct FieldPathSource<TRoot> : ISource
            where TRoot : struct, ISource
        {
            private readonly FieldInfo[]? path;

            /// <summary>
            /// Constructs a source for the root itself (an empty path).
            /// </summary>
            /// <param name="root">The root source.</param>
            public FieldPathSource(in TRoot root)
            {
                Root = root;
                path = null;
            }

            private FieldPathSource(in TRoot root, FieldInfo[] fieldPath)
            {
                Root = root;
                path = fieldPath;
            }

            /// <summary>
            /// Returns the root source.
            /// </summary>
            public TRoot Root { get; }

            /// <summary>
            /// Returns the number of fields on the path.
            /// </summary>
            public int Depth => path?.Length ?? 0;

            /// <summary cref="ISource.SourceType"/>
            public Type SourceType => path is null ? Root.SourceType : path[path.Length - 1].FieldType;

            /// <summary>
            /// Returns a source for the given field of this source.
            /// </summary>
            /// <param name="field">The field.</param>
            public FieldPathSource<TRoot> Append(FieldInfo field)
            {
                int depth = Depth;
                var newPath = new FieldInfo[depth + 1];
                if (path is not null)
                    Array.Copy(path, newPath, depth);
                newPath[depth] = field;
                return new FieldPathSource<TRoot>(Root, newPath);
            }

            /// <summary>
            /// Emits the address of the field.
            /// </summary>
            public readonly void EmitLoadSourceAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                Root.EmitLoadSourceAddress(emitter);
                if (path is null)
                    return;
                foreach (var field in path)
                    emitter.Emit(OpCodes.Ldflda, field);
            }

            /// <summary>
            /// Emits the value of the field.
            /// </summary>
            public readonly void EmitLoadSource<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                Root.EmitLoadSource(emitter);
                if (path is null)
                    return;
                foreach (var field in path)
                    emitter.Emit(OpCodes.Ldfld, field);
            }
        }

        /// <summary>
        /// A field of a structure reached from a root target through a path of fields.
        /// </summary>
        /// <typeparam name="TRoot">The root target type.</typeparam>
        protected readonly struct FieldPathTarget<TRoot> : ITarget
            where TRoot : struct, ITarget
        {
            private readonly FieldInfo[]? path;

            /// <summary>
            /// Constructs a target for the root itself (an empty path).
            /// </summary>
            /// <param name="root">The root target.</param>
            public FieldPathTarget(in TRoot root)
            {
                Root = root;
                path = null;
            }

            private FieldPathTarget(in TRoot root, FieldInfo[] fieldPath)
            {
                Root = root;
                path = fieldPath;
            }

            /// <summary>
            /// Returns the root target.
            /// </summary>
            public TRoot Root { get; }

            /// <summary>
            /// Returns the number of fields on the path.
            /// </summary>
            public int Depth => path?.Length ?? 0;

            /// <summary cref="ITarget.TargetType"/>
            public Type TargetType => path is null ? Root.TargetType : path[path.Length - 1].FieldType;

            /// <summary>
            /// Returns a target for the given field of this target.
            /// </summary>
            /// <param name="field">The field.</param>
            public FieldPathTarget<TRoot> Append(FieldInfo field)
            {
                int depth = Depth;
                var newPath = new FieldInfo[depth + 1];
                if (path is not null)
                    Array.Copy(path, newPath, depth);
                newPath[depth] = field;
                return new FieldPathTarget<TRoot>(Root, newPath);
            }

            /// <summary>
            /// Emits the address of the field.
            /// </summary>
            public readonly void EmitLoadTargetAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                Root.EmitLoadTargetAddress(emitter);
                if (path is null)
                    return;
                foreach (var field in path)
                    emitter.Emit(OpCodes.Ldflda, field);
            }

            /// <summary>
            /// Emits a store of the source value into the field.
            /// </summary>
            public readonly void EmitStoreTarget<TILEmitter, TSource>(
                in TILEmitter emitter,
                in TSource source)
                where TILEmitter : struct, IILEmitter
                where TSource : struct, IRawValueSource
            {
                if (path is null)
                {
                    Root.EmitStoreTarget(emitter, source);
                    return;
                }
                // the parent's address, the value, stfld on the last field
                Root.EmitLoadTargetAddress(emitter);
                for (int i = 0; i < path.Length - 1; ++i)
                    emitter.Emit(OpCodes.Ldflda, path[i]);
                source.EmitLoadSource(emitter);
                emitter.Emit(OpCodes.Stfld, path[path.Length - 1]);
            }
        }

        /// <summary>
        /// A view-parameter source.
        /// </summary>
        protected readonly struct ViewSource<TSource> : ISource
            where TSource : struct, ISource
        {
            /// <summary>
            /// Constructs a new view source.
            /// </summary>
            /// <param name="typeInformationManager">
            /// The parent type information manager.
            /// </param>
            /// <param name="source">The underlying source.</param>
            /// <param name="viewParameter">The view parameter to map.</param>
            public ViewSource(
                TypeInformationManager typeInformationManager,
                in TSource source,
                in SeparateViewEntryPoint.ViewParameter viewParameter)
            {
                Source = source;
                SourceType = viewParameter.ViewType;
                ParameterType = typeInformationManager.GetTypeInfo(
                    viewParameter.ParameterType);
                AccessChain = viewParameter.SourceChain;
            }

            /// <summary>
            /// Returns the underlying source.
            /// </summary>
            public TSource Source { get; }

            /// <summary cref="ISource.SourceType"/>
            public Type SourceType { get; }

            /// <summary>
            /// Returns the parameter type.
            /// </summary>
            public TypeInformationManager.TypeInformation ParameterType { get; }

            /// <summary>
            /// Returns the access chain to resolve the actual view instance.
            /// </summary>
            public FieldAccessChain AccessChain { get; }

            /// <summary>
            /// Loads a nested access chain address.
            /// </summary>
            public readonly void EmitLoadSourceAddress<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                Source.EmitLoadSourceAddress(emitter);
                var type = ParameterType;
                foreach (var fieldIndex in AccessChain)
                {
                    emitter.Emit(OpCodes.Ldflda, type.Fields[(int)fieldIndex]);
                    type = type.GetFieldTypeInfo((int)fieldIndex);
                }
            }

            /// <summary>
            /// Loads a nested access chain.
            /// </summary>
            public readonly void EmitLoadSource<TILEmitter>(in TILEmitter emitter)
                where TILEmitter : struct, IILEmitter
            {
                Source.EmitLoadSource(emitter);
                var type = ParameterType;
                foreach (var fieldIndex in AccessChain)
                {
                    emitter.Emit(OpCodes.Ldfld, type.Fields[(int)fieldIndex]);
                    type = type.GetFieldTypeInfo((int)fieldIndex);
                }
            }
        }

        /// <summary>
        /// An abstract argument mapping handler.
        /// </summary>
        protected interface IMappingHandler
        {
            /// <summary>
            /// Emits a mapping command that maps a kernel argument.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <typeparam name="TSource">The value source type.</typeparam>
            /// <param name="emitter">The target emitter.</param>
            /// <param name="source">The value source.</param>
            /// <param name="argumentIndex">The index of the kernel argument.</param>
            void MapArgument<TILEmitter, TSource>(
                in TILEmitter emitter,
                in TSource source,
                int argumentIndex)
                where TILEmitter : struct, IILEmitter
                where TSource : struct, ISource;
        }

        /// <summary>
        /// An abstract argument mapping handler.
        /// </summary>
        /// <typeparam name="T">The custom return type of this mapper.</typeparam>
        protected interface IStructMappingHandler<T>
        {
            /// <summary>
            /// Returns true if the current kernel supports an implicit kernel length.
            /// </summary>
            /// <param name="indexType">The current index type (if any).</param>
            /// <returns>
            /// True, if the current kernel supports an implicit kernel length.
            /// </returns>
            bool CanMapKernelLength(out Type indexType);

            /// <summary>
            /// Maps a kernel length parameter.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <typeparam name="TTarget">The value target type.</typeparam>
            /// <param name="emitter">The target emitter.</param>
            /// <param name="kernelLengthTarget">The length target.</param>
            void MapKernelLength<TILEmitter, TTarget>(
                in TILEmitter emitter,
                in StructureTarget<TTarget> kernelLengthTarget)
                where TILEmitter : struct, IILEmitter
                where TTarget : struct, ITarget;

            /// <summary>
            /// Emits a mapping command that maps all kernel arguments via a struct.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <param name="emitter">The target emitter.</param>
            /// <param name="local">The local variable reference.</param>
            /// <param name="rawSizeInBytesWithoutPadding">
            /// The raw size in bytes of the argument structure without taking the
            /// structure-conversion induced alignment padding into account.
            /// </param>
            T MapArgumentStruct<TILEmitter>(
                in TILEmitter emitter,
                ILLocal local,
                int rawSizeInBytesWithoutPadding)
                where TILEmitter : struct, IILEmitter;
        }

        /// <summary>
        /// An abstract argument mapping handler.
        /// </summary>
        protected interface ISeparateViewMappingHandler
        {
            /// <summary>
            /// Emits a set of commands that map an implementation view instance
            /// and stores the converted instance into the given target.
            /// </summary>
            /// <typeparam name="TILEmitter">The emitter type.</typeparam>
            /// <typeparam name="TSource">The value source type.</typeparam>
            /// <param name="emitter">The current emitter.</param>
            /// <param name="source">The value source.</param>
            /// <param name="viewParameter">The source view parameter.</param>
            /// <param name="viewArgumentIndex">The argument index.</param>
            void MapViewArgument<TILEmitter, TSource>(
                in TILEmitter emitter,
                in TSource source,
                in SeparateViewEntryPoint.ViewParameter viewParameter,
                int viewArgumentIndex)
                where TILEmitter : struct, IILEmitter
                where TSource : struct, ISource;
        }

        #endregion

        #region Static

        /// <summary>
        /// Constructs a new field name based on the relative field index within a
        /// dynamically generated structure.
        /// </summary>
        /// <param name="index">The relative field index.</param>
        /// <returns>The field name.</returns>
        private static string GetFieldName(int index)
        {
            Debug.Assert(index >= 0, "Invalid field index");
            return StructureType.GetFieldName(index);
        }

        #endregion

        #region Instance

        /// <summary>
        /// The internal type mapping (from old to new types). Every access locks it: one mapper serves every accelerator
        /// of its backend (the CPU backend's is the Context's DefaultILBackend, shared by all CPU accelerators of the
        /// context), and loads on two accelerators compile in parallel, so two threads could Add to the dictionary at
        /// once, and Context.ClearCache cleared it with no lock at all.
        /// </summary>
        private readonly Dictionary<Type, Type> typeMapping =
            new Dictionary<Type, Type>();

        /// <summary>
        /// Constructs a new argument mapper.
        /// </summary>
        /// <param name="context">The current context.</param>
        protected ArgumentMapper(Context context)
        {
            if (context is null)
                throw new ArgumentNullException(nameof(context));

            RuntimeSystem = context.RuntimeSystem;
            TypeContext = context.TypeContext;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the current runtime system.
        /// </summary>
        public RuntimeSystem RuntimeSystem { get; }

        /// <summary>
        /// Returns the current type context.
        /// </summary>
        public IRTypeContext TypeContext { get; }

        #endregion

        #region Methods

        /// <summary>
        /// Maps a view type to its implementation specific type.
        /// </summary>
        /// <param name="viewType">The view type.</param>
        /// <param name="elementType">The element type.</param>
        /// <returns>The resulting implementation type.</returns>
        protected abstract Type MapViewType(Type viewType, Type elementType);

        /// <summary>
        /// Maps the given structure type to a compatible structure type.
        /// </summary>
        /// <param name="structType">The structure type to map.</param>
        /// <returns>The mapped structure type.</returns>
        protected Type MapStructType(Type structType)
        {
            // Check all element types
            var typeInfo = TypeContext.GetTypeInfo(structType);
            var sourceFields = typeInfo.Fields;
            if (sourceFields.Length < 1)
                return structType;

            var nestedTypes = InlineList<Type>.Create(sourceFields.Length);
            // Force custom type for reference types (display classes) since
            // they can't be used as value types directly
            bool requireCustomType = !structType.IsValueType;
            for (int i = 0, e = sourceFields.Length; i < e; ++i)
            {
                var sourceFieldType = sourceFields[i].FieldType;
                var fieldType = MapType(sourceFieldType);
                requireCustomType |= fieldType != sourceFieldType;
                nestedTypes.Add(fieldType);
            }
            if (!requireCustomType)
                return structType;

            // We need a custom structure type and map all fields
            using var scopedLock = RuntimeSystem.DefineRuntimeStruct(
                out var typeBuilder);
            for (int i = 0, e = sourceFields.Length; i < e; ++i)
            {
                typeBuilder.DefineField(
                    GetFieldName(i),
                    nestedTypes[i],
                    FieldAttributes.Public);
            }
            // Build wrapper type and return it
            var mappedStructType = typeBuilder.CreateType();
            CheckFieldPlacement(structType, mappedStructType);
            return mappedStructType;
        }

        /// <summary>
        /// Checks that .NET places the fields of a rebuilt structure where a kernel expects
        /// them: one behind the other. It places them as it likes if one of them is a tuple.
        /// </summary>
        /// <param name="structType">The source type.</param>
        /// <param name="mappedStructType">The type that has been built for it.</param>
        private void CheckFieldPlacement(Type structType, Type mappedStructType)
        {
            var typeInfo = TypeContext.GetTypeInfo(mappedStructType);
            if (typeInfo.ByteOffsets.IsDefault)
                return;
            int endOffset = 0;
            for (int i = 0, e = typeInfo.NumFields; i < e; ++i)
            {
                var fieldType = typeInfo.FieldTypes[i];
                int alignment = GetAlignment(fieldType);
                int offset = (endOffset + alignment - 1) / alignment * alignment;
                if (typeInfo.Fields[i].Name != GetFieldName(i) ||
                    typeInfo.ByteOffsets[i] != offset)
                {
                    throw new NotSupportedException(
                        $"The structure {structType} holds a tuple beside views or " +
                        "captured variables, and .NET places its fields in an order of " +
                        "its own. Pass the tuple as a kernel parameter of its own, or " +
                        "use a structure instead of the tuple.");
                }
                endOffset = offset + Interop.SizeOf(fieldType);
            }
        }

        /// <summary>
        /// Registers a type mapping entry and returns the mapped type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <param name="mappedType">The target type.</param>
        /// <returns>The mapped type.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        protected Type RegisterTypeMapping(Type type, Type mappedType)
        {
            lock (typeMapping)
            {
                // another thread may have mapped the same type meanwhile: every caller then uses the first mapping
                if (!typeMapping.TryAdd(type, mappedType))
                    return typeMapping[type];
            }
            return mappedType;
        }

        /// <summary>
        /// Maps the given source type to a compatible target type.
        /// </summary>
        /// <param name="type">The source type.</param>
        /// <returns>The compatible target type.</returns>
        [SuppressMessage(
            "Style",
            "IDE0046:Convert to conditional expression",
            Justification = "Difficult to understand in this case")]
        protected Type MapType(Type type)
        {
            Debug.Assert(type != null, "Invalid source type");
            lock (typeMapping)
            {
                if (typeMapping.TryGetValue(type, out Type? mappedType))
                    return mappedType;
            }

            if (type.IsByRef)
            {
                throw new NotSupportedException(
                    ErrorMessages.NotSupportedByRefKernelParameters);
            }
            else if (type.IsArray)
            {
                throw new NotSupportedException(string.Format(
                    ErrorMessages.NotSupportedClassType,
                    type));
            }
            else if (type.IsClass)
            {
                // Allow compiler-generated display classes (capturing lambda
                // captures) to be mapped as struct types
                if (type.IsDefined(
                    typeof(System.Runtime.CompilerServices
                        .CompilerGeneratedAttribute), false))
                {
                    return RegisterTypeMapping(type, MapStructType(type));
                }
                throw new NotSupportedException(string.Format(
                    ErrorMessages.NotSupportedClassType,
                    type));
            }
            else if (type == typeof(void))
            {
                throw new NotSupportedException(ErrorMessages.NotSupportedVoidType);
            }
            else if (type.IsPointer || type.IsVoidPtr())
            {
                throw new NotSupportedException(string.Format(
                    ErrorMessages.NotSupportedPointerType,
                    type));
            }
            else if (type.IsDelegate())
            {
                throw new NotSupportedException(string.Format(
                    ErrorMessages.NotSupportedDelegateType,
                    type));
            }

            if (type.IsILGPUPrimitiveType())
                return RegisterTypeMapping(type, type);
            else if (type.IsPointer)
                return RegisterTypeMapping(type, typeof(void*));
            else if (type.IsEnum)
                return RegisterTypeMapping(type, type.GetEnumUnderlyingType());
            else if (type.IsArrayViewType(out Type? elementType))
                return RegisterTypeMapping(type, MapViewType(type, elementType));
            else
                return RegisterTypeMapping(type, MapStructType(type));
        }

        /// <summary>
        /// Emits a set of commands that map an implementation view instance
        /// and stores the converted instance into the given target.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TSource">The value source type.</typeparam>
        /// <typeparam name="TTarget">The value target type.</typeparam>
        /// <param name="emitter">The current emitter.</param>
        /// <param name="elementType">The element type.</param>
        /// <param name="source">The value source.</param>
        /// <param name="target">The value target.</param>
        protected abstract void MapViewInstance<TILEmitter, TSource, TTarget>(
            in TILEmitter emitter,
            Type elementType,
            in TSource source,
            in TTarget target)
            where TILEmitter : struct, IILEmitter
            where TSource : struct, ISource
            where TTarget : struct, ITarget;

        /// <summary>
        /// Maps a specific structure instance.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TSource">The value source type.</typeparam>
        /// <typeparam name="TTarget">The value target type.</typeparam>
        /// <param name="emitter">The current emitter.</param>
        /// <param name="source">The value source.</param>
        /// <param name="target">The value target.</param>
        protected void MapStructInstance<TILEmitter, TSource, TTarget>(
            in TILEmitter emitter,
            in TSource source,
            in TTarget target)
            where TILEmitter : struct, IILEmitter
            where TSource : struct, ISource
            where TTarget : struct, ITarget =>
            // The root enters the path types once; the walk below never wraps them again, so its instantiations are
            // fixed per root type (see FieldPathSource).
            MapStructFields(
                emitter,
                new FieldPathSource<TSource>(source),
                new FieldPathTarget<TTarget>(target));

        /// <summary>
        /// Maps every field of a structure reached through a field path.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TRootSource">The root source type.</typeparam>
        /// <typeparam name="TRootTarget">The root target type.</typeparam>
        /// <param name="emitter">The current emitter.</param>
        /// <param name="source">The structure source.</param>
        /// <param name="target">The structure target.</param>
        private void MapStructFields<TILEmitter, TRootSource, TRootTarget>(
            in TILEmitter emitter,
            in FieldPathSource<TRootSource> source,
            in FieldPathTarget<TRootTarget> target)
            where TILEmitter : struct, IILEmitter
            where TRootSource : struct, ISource
            where TRootTarget : struct, ITarget
        {
            // Resolve type info of source and target types
            var sourceInfo = TypeContext.GetTypeInfo(source.SourceType);
            var targetInfo = TypeContext.GetTypeInfo(target.TargetType);
            Debug.Assert(
                sourceInfo.NumFields == targetInfo.NumFields,
                "Incompatible types");

            // Map all field entries
            for (int i = 0, e = sourceInfo.NumFields; i < e; ++i)
            {
                MapPathInstance(
                    emitter,
                    source.Append(sourceInfo.Fields[i]),
                    target.Append(targetInfo.Fields[i]));
            }
        }

        /// <summary>
        /// Maps a value instance reached through a field path (the same cases as
        /// <see cref="MapInstance{TILEmitter, TSource, TTarget}(in TILEmitter, in TSource, in TTarget)"/>).
        /// </summary>
        private void MapPathInstance<TILEmitter, TRootSource, TRootTarget>(
            in TILEmitter emitter,
            in FieldPathSource<TRootSource> source,
            in FieldPathTarget<TRootTarget> target)
            where TILEmitter : struct, IILEmitter
            where TRootSource : struct, ISource
            where TRootTarget : struct, ITarget
        {
            var sourceType = source.SourceType;
            if (sourceType == target.TargetType ||
                sourceType.IsEnum)
            {
                // Copy object from source to target
                target.EmitStoreTarget(emitter, source);
            }
            else if (sourceType.IsArrayViewType(out Type? elementType))
            {
                MapViewInstance(emitter, elementType, source, target);
            }
            else
            {
                MapStructFields(emitter, source, target);
            }
        }

        /// <summary>
        /// Maps a value instance.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TSource">The value source type.</typeparam>
        /// <typeparam name="TTarget">The value target type.</typeparam>
        /// <param name="emitter">The current emitter.</param>
        /// <param name="source">The value source.</param>
        /// <param name="target">The value target.</param>
        protected void MapInstance<TILEmitter, TSource, TTarget>(
            in TILEmitter emitter,
            in TSource source,
            in TTarget target)
            where TILEmitter : struct, IILEmitter
            where TSource : struct, ISource
            where TTarget : struct, ITarget
        {
            var sourceType = source.SourceType;
            if (sourceType == target.TargetType ||
                sourceType.IsEnum)
            {
                // Copy object from source to target
                target.EmitStoreTarget(emitter, source);
            }
            else if (sourceType.IsArrayViewType(out Type? elementType))
            {
                MapViewInstance(emitter, elementType, source, target);
            }
            else
            {
                MapStructInstance(emitter, source, target);
            }
        }

        /// <summary>
        /// Maps a single parameter value.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TTarget">The value target type.</typeparam>
        /// <param name="emitter">The current emitter.</param>
        /// <param name="parameters">The parameter collection to map.</param>
        /// <param name="index">The source parameter index.</param>
        /// <param name="parameterTarget">The parameter local target.</param>
        private void MapParameter<TILEmitter, TTarget>(
            in TILEmitter emitter,
            in ParameterCollection parameters,
            int index,
            TTarget parameterTarget)
            where TILEmitter : struct, IILEmitter
            where TTarget : struct, ITarget
        {
            if (parameters.IsByRef(index))
            {
                throw new NotSupportedException(
                    ErrorMessages.InvalidEntryPointParameter);
            }

            // Load parameter argument and map instance
            var parameterType = parameters.ParameterTypes[index];
            var parameterIndex = index + Kernel.KernelParameterOffset;
            var argumentSource = new ArgumentSource(parameterType, parameterIndex);

            // Perform actual instance mapping on local
            MapInstance(emitter, argumentSource, parameterTarget);
        }

        /// <summary>
        /// Creates code that maps the given parameter specification to
        /// a compatible representation.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TMappingHandler">The handler type.</typeparam>
        /// <param name="emitter">The target emitter to write to.</param>
        /// <param name="mappingHandler">The target mapping handler to use.</param>
        /// <param name="parameters">The parameter collection to map.</param>
        protected void MapArguments<TILEmitter, TMappingHandler>(
            in TILEmitter emitter,
            in TMappingHandler mappingHandler,
            in ParameterCollection parameters)
            where TILEmitter : struct, IILEmitter
            where TMappingHandler : struct, IMappingHandler
        {
            // Map all parameters
            for (int i = 0, e = parameters.Count; i < e; ++i)
            {
                var paramType = parameters.ParameterTypes[i];
                try
                {
                    // Ensure kernel parameters are blittable. A top-level bool is the exception: it is passed as
                    // ONE byte (the CLR's in-memory bool) and every backend declares a 1-byte parameter for it and
                    // tests it against 0 (SpawnDev, 2026-10-01 - BoolScalarParam_TrueAndFalse_Arrive). A bool
                    // inside a struct stays rejected (the struct's device layout is not 1-byte-bool everywhere).
                    if (paramType != typeof(bool) && paramType != typeof(char)
                        && !TypeContext.GetTypeInfo(paramType).IsValidKernelParameter)
                    {
                        throw new NotSupportedException(
                            string.Format(
                                RuntimeErrorMessages.NotSupportedNonBlittableType,
                                paramType.FullName));
                    }

                    // Map type and store the mapped instance in a pinned local
                    var mappedType = MapType(paramType);
                    var mappingLocal = emitter.DeclarePinnedLocal(mappedType);
                    var localTarget = new LocalTarget(mappingLocal);

                    // Perform actual instance mapping on local
                    MapParameter(emitter, parameters, i, localTarget);

                    // Map the argument from the pinned local
                    var localSource = new LocalSource(mappingLocal);
                    mappingHandler.MapArgument(emitter, localSource, i);
                }
                catch (NotSupportedException nse)
                {
                    throw new ArgumentException(
                        string.Format(
                            ErrorMessages.NotSupportedKernelParameterType,
                            paramType),
                        nse);
                }
            }
        }

        /// <summary>
        /// Creates code that maps the given parameter specification to
        /// a compatible representation.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TMappingHandler">The handler type.</typeparam>
        /// <typeparam name="T">The custom handler type of this mapper.</typeparam>
        /// <param name="emitter">The target emitter to write to.</param>
        /// <param name="mappingHandler">The target mapping handler to use.</param>
        /// <param name="parameters">The parameter collection to map.</param>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.EmittedType)]
        protected T MapArgumentsStruct<TILEmitter, TMappingHandler, T>(
            in TILEmitter emitter,
            in TMappingHandler mappingHandler,
            in ParameterCollection parameters)
            where TILEmitter : struct, IILEmitter
            where TMappingHandler : struct, IStructMappingHandler<T>
        {
            // Map type and store the mapped instance in a pinned local
            var argumentType = CreateArgumentStructType<TMappingHandler, T>(
                mappingHandler,
                parameters,
                out int? explicitLastOffset);

            var mappingLocal = emitter.DeclarePinnedLocal(argumentType);
            var localTarget = new LocalTarget(mappingLocal);

            // Map the kernel length separately (if any)
            var kernelLength = argumentType.GetField(KernelLengthField);
            if (kernelLength != null)
            {
                var kernelLengthLocal = new StructureTarget<LocalTarget>(
                    localTarget,
                    kernelLength);
                mappingHandler.MapKernelLength(emitter, kernelLengthLocal);
            }

            // Map all parameter instances
            for (int i = 0, e = parameters.Count; i < e; ++i)
            {
                var fieldTarget = new StructureTarget<LocalTarget>(
                    localTarget,
                    argumentType.GetField(GetFieldName(i)).AsNotNull());

                // Perform actual instance mapping on local
                MapParameter(emitter, parameters, i, fieldTarget);
            }

            // Compute the actual raw size of the argument structure without taking
            // the actual alignment-induced padding into account
            var lastFieldName = GetFieldName(parameters.Count - 1);
            int lastOffset = explicitLastOffset ??
                Marshal.OffsetOf(argumentType, lastFieldName).ToInt32();
            int lastFieldSize = Interop.SizeOf(
                argumentType.GetField(lastFieldName).AsNotNull().FieldType);

            // Map the whole argument structure
            return mappingHandler.MapArgumentStruct(
                emitter,
                mappingLocal,
                lastOffset + lastFieldSize);
        }

        /// <summary>
        /// Returns true if the given (mapped) type is a tuple or holds one: .NET places
        /// the fields of a tuple as it likes and knows no marshalled layout of a structure
        /// that has one inside.
        /// </summary>
        private bool HoldsTuple(Type type) =>
            type.IsValueType && TypeContext.GetTypeInfo(type).HoldsTuple;

        /// <summary>
        /// Returns the alignment of the given (mapped) type in bytes: the one of its most
        /// strictly aligned field.
        /// </summary>
        private int GetAlignment(Type type)
        {
            if (!type.IsValueType)
                return IntPtr.Size;
            if (type.IsEnum)
                type = type.GetEnumUnderlyingType();
            if (type.IsPrimitive)
                return Interop.SizeOf(type);
            var fieldTypes = TypeContext.GetTypeInfo(type).FieldTypes;
            if (fieldTypes.Length < 1)
                return Interop.SizeOf(type);
            int alignment = 1;
            foreach (var fieldType in fieldTypes)
                alignment = Math.Max(alignment, GetAlignment(fieldType));
            return alignment;
        }

        /// <summary>
        /// Creates a mapping argument structure type.
        /// </summary>
        /// <typeparam name="TMappingHandler">The handler type.</typeparam>
        /// <typeparam name="T">The custom handler type of this mapper.</typeparam>
        /// <param name="mappingHandler">The target mapping handler to use.</param>
        /// <param name="parameters">The parameter collection to map.</param>
        /// <param name="explicitLastOffset">
        /// The offset of the last parameter in bytes if the fields were placed explicitly.
        /// </param>
        /// <returns>The argument mapping structure type.</returns>
        private Type CreateArgumentStructType<TMappingHandler, T>(
            in TMappingHandler mappingHandler,
            in ParameterCollection parameters,
            out int? explicitLastOffset)
            where TMappingHandler : struct, IStructMappingHandler<T>
        {
            // Map all parameter types
            bool placeExplicitly = false;
            var mappedTypes = new Type[parameters.Count];
            for (int i = 0, e = parameters.Count; i < e; ++i)
            {
                var paramType = parameters.ParameterTypes[i];
                try
                {
                    // Ensure kernel parameters are blittable. A top-level bool is the exception: it is passed as
                    // ONE byte (the CLR's in-memory bool) and every backend declares a 1-byte parameter for it and
                    // tests it against 0 (SpawnDev, 2026-10-01 - BoolScalarParam_TrueAndFalse_Arrive). A bool
                    // inside a struct stays rejected (the struct's device layout is not 1-byte-bool everywhere).
                    if (paramType != typeof(bool) && paramType != typeof(char)
                        && !TypeContext.GetTypeInfo(paramType).IsValidKernelParameter)
                    {
                        throw new NotSupportedException(
                            string.Format(
                                RuntimeErrorMessages.NotSupportedNonBlittableType,
                                paramType.FullName));
                    }
                    mappedTypes[i] = MapType(paramType);
                }
                catch (NotSupportedException nse)
                {
                    throw new ArgumentException(
                        string.Format(
                            ErrorMessages.NotSupportedKernelParameterType,
                            paramType),
                        nse);
                }
                placeExplicitly |= HoldsTuple(mappedTypes[i]);
            }

            using var scopedLock = RuntimeSystem.DefineRuntimeStruct(
                placeExplicitly,
                out var typeBuilder);

            // Places a field behind the ones before it, as a kernel does with its parameters
            explicitLastOffset = null;
            int endOffset = 0;
            int? Place(FieldBuilder field, Type type)
            {
                if (!placeExplicitly)
                    return null;
                int alignment = GetAlignment(type);
                int offset = (endOffset + alignment - 1) / alignment * alignment;
                field.SetOffset(offset);
                endOffset = offset + Interop.SizeOf(type);
                return offset;
            }

            // Define the main kernel length
            if (mappingHandler.CanMapKernelLength(out var indexType))
            {
                var lengthField = typeBuilder.DefineField(
                    KernelLengthField,
                    indexType,
                    FieldAttributes.Public);
                Place(lengthField, indexType);
            }

            // Define all parameter fields
            for (int i = 0, e = parameters.Count; i < e; ++i)
            {
                var mappedType = mappedTypes[i];
                var field = typeBuilder.DefineField(
                    GetFieldName(i),
                    mappedType,
                    FieldAttributes.Public);
                explicitLastOffset = Place(field, mappedType);

                // The size of the arguments is taken from Marshal.OffsetOf, which counts a
                // bool as the 4-byte BOOL of Windows unless it is told otherwise. In memory
                // and in the kernel it is one byte, so an argument behind (byte, bool) gave
                // CUDA a size it refused ("too many resources requested for launch"). A char
                // counts as one byte of ANSI text unless it is told otherwise.
                if (mappedType == typeof(bool) || mappedType == typeof(char))
                {
                    field.SetCustomAttribute(new CustomAttributeBuilder(
                        typeof(MarshalAsAttribute).GetConstructor(
                            new[] { typeof(UnmanagedType) }).AsNotNull(),
                        new object[]
                        {
                            mappedType == typeof(bool)
                                ? UnmanagedType.U1
                                : UnmanagedType.U2
                        }));
                }
            }

            return typeBuilder.CreateType();
        }

        /// <summary>
        /// Creates code that maps (potentially nested) views of kernel arguments
        /// separately.
        /// </summary>
        /// <typeparam name="TILEmitter">The emitter type.</typeparam>
        /// <typeparam name="TMappingHandler">The handler type.</typeparam>
        /// <param name="emitter">The target emitter to write to.</param>
        /// <param name="mappingHandler">The target mapping handler to use.</param>
        /// <param name="typeInformationManager">
        /// The parent type information manager.
        /// </param>
        /// <param name="entryPoint">The entry point to use.</param>
        protected static void MapViews<TILEmitter, TMappingHandler>(
            in TILEmitter emitter,
            in TMappingHandler mappingHandler,
            TypeInformationManager typeInformationManager,
            SeparateViewEntryPoint entryPoint)
            where TILEmitter : struct, IILEmitter
            where TMappingHandler : struct, ISeparateViewMappingHandler
        {
            Debug.Assert(entryPoint != null, "Invalid entry point");

            // Resolve all information from all kernel arguments
            int viewArgumentIndex = 0;
            var specification = entryPoint.Parameters;
            for (int i = 0, e = specification.Count; i < e; ++i)
            {
                if (specification.IsByRef(i))
                {
                    throw new NotSupportedException(
                        ErrorMessages.InvalidEntryPointParameter);
                }

                // Check for matching view specifications
                if (!entryPoint.TryGetViewParameters(i, out var views))
                    continue;

                // Load parameter argument source and resolve the access chain
                var parameterType = specification.ParameterTypes[i];
                var parameterIndex = i + Kernel.KernelParameterOffset;
                var argumentSource = new ArgumentSource(parameterType, parameterIndex);

                // Map all view parameters
                foreach (var view in views)
                {
                    var viewSource = new ViewSource<ArgumentSource>(
                        typeInformationManager,
                        argumentSource,
                        view);
                    mappingHandler.MapViewArgument(
                        emitter,
                        viewSource,
                        view,
                        viewArgumentIndex++);
                }
            }
        }

        /// <summary>
        /// Clears internal caches.
        /// </summary>
        /// <param name="mode">The clear mode.</param>
        public void ClearCache(ClearCacheMode mode)
        {
            lock (typeMapping)
                typeMapping.Clear();
        }

        #endregion
    }
}
