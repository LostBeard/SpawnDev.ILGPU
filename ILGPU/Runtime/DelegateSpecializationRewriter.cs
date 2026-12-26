// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 SpawnDev
//
// File: DelegateSpecializationRewriter.cs
//
// IL rewriter that creates a synthetic kernel method where
// DelegateSpecialization<T>.Value.Invoke() calls are replaced with
// direct calls to the resolved target method.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;

namespace ILGPU.Runtime
{
    /// <summary>
    /// Creates synthetic kernel methods that inline delegate specialization
    /// calls as direct method calls to the resolved target.
    /// </summary>
    internal static partial class DelegateSpecializationRewriter
    {
        /// <summary>
        /// A stable (cross-process, cross-machine) 64-bit FNV-1a hash of a specialization: the kernel's and every target's
        /// declaring type, name, generic arguments and parameter types, with the target's parameter index. Never
        /// <see cref="object.GetHashCode"/> (per-process, and not unique).
        /// </summary>
        internal static string StableSpecializationHash(
            MethodInfo originalMethod,
            Dictionary<int, MethodInfo> targetMethods)
        {
            static string Sig(MethodInfo m)
            {
                var generic = m.IsGenericMethod
                    ? "<" + string.Join(",", m.GetGenericArguments().Select(t => t.FullName ?? t.Name)) + ">"
                    : "";
                return (m.DeclaringType?.FullName ?? "<global>") + "." + m.Name + generic + "(" +
                    string.Join(",", m.GetParameters().Select(p => p.ParameterType.FullName ?? p.ParameterType.Name)) + ")";
            }
            var text = Sig(originalMethod) + "|" + string.Join("|",
                targetMethods.OrderBy(kv => kv.Key).Select(kv => kv.Key + "=" + Sig(kv.Value)));
            ulong hash = 14695981039346656037UL;
            foreach (char c in text)
            {
                hash ^= c;
                hash *= 1099511628211UL;
            }
            return hash.ToString("x16");
        }

        /// <summary>
        /// Creates a new static method that is identical to the original
        /// kernel but with DelegateSpecialization parameters removed and
        /// their Invoke() calls replaced with direct calls to the target. Static
        /// methods that get such a parameter from it are specialized in the same way.
        /// </summary>
        /// <param name="originalMethod">The kernel method with DelegateSpecialization params.</param>
        /// <param name="targetMethods">
        /// Map from DelegateSpecialization parameter index to the target MethodInfo.
        /// </param>
        /// <returns>
        /// A MethodInfo for the synthetic method that can be compiled by ILGPU.
        /// </returns>
        public static MethodInfo RewriteKernel(
            MethodInfo originalMethod,
            Dictionary<int, MethodInfo> targetMethods) =>
            new MethodRewriter(originalMethod, targetMethods, null).Rewrite();

        /// <summary>
        /// Creates the type builder of a specialized method.
        /// </summary>
        private static TypeBuilder DefineType(
            MethodInfo originalMethod,
            Dictionary<int, MethodInfo> targetMethods)
        {
            // Create a dynamic assembly with IgnoresAccessChecksTo
            // so the synthetic method can call private/internal targets.
            // Its NAME is part of the kernel's identity (every variant's type is "DelegateSpecKernel" and its method
            // "<orig>_Specialized", so the assembly is what tells two specializations apart). It is DETERMINISTIC - a
            // hash of the kernel and its targets - not a GUID: the same specialization gets the same identity in every
            // session, so its compiled shader can be stored and reused (SpawnDev.ILGPU ShaderArtifactCache export /
            // import); a GUID made these the only kernels an app recompiled on every start (3 per Anaglyphohol page).
            var asmName = new AssemblyName("ILGPUDelegateSpec_" +
                originalMethod.Name + "_" + StableSpecializationHash(originalMethod, targetMethods));

            // Collect all assemblies we need access to
            var accessAssemblies = new HashSet<string>();
            accessAssemblies.Add(
                originalMethod.DeclaringType!.Assembly.GetName().Name!);
            foreach (var target in targetMethods.Values)
                accessAssemblies.Add(
                    target.DeclaringType!.Assembly.GetName().Name!);

            // Build assembly with IgnoresAccessChecksTo attributes
            var asmBuilder = AssemblyBuilder.DefineDynamicAssembly(
                asmName, AssemblyBuilderAccess.Run,
                GetIgnoresAccessChecksAttributes(accessAssemblies));

            var modBuilder = asmBuilder.DefineDynamicModule(asmName.Name!);
            return modBuilder.DefineType(
                "DelegateSpecKernel",
                TypeAttributes.Public | TypeAttributes.Abstract |
                TypeAttributes.Sealed);
        }

        /// <summary>
        /// Returns the attributes with which a dynamic assembly can use what is not public
        /// in others.
        /// </summary>
        /// <param name="assemblies">The names of the other assemblies.</param>
        internal static List<CustomAttributeBuilder> GetIgnoresAccessChecksAttributes(
            IEnumerable<string> assemblies)
        {
            var attributes = new List<CustomAttributeBuilder>();
            var constructor = GetOrCreateIgnoresAccessChecksCtor();
            if (constructor != null)
            {
                foreach (var assembly in assemblies)
                {
                    attributes.Add(new CustomAttributeBuilder(
                        constructor,
                        new object[] { assembly }));
                }
            }
            return attributes;
        }

        private static ConstructorInfo? _ignoresAccessCtor;
        private static bool _ignoresAccessCtorResolved;

        /// <summary>
        /// Gets the IgnoresAccessChecksToAttribute constructor, creating
        /// it in a helper assembly if it doesn't exist in the runtime.
        /// </summary>
        private static ConstructorInfo? GetOrCreateIgnoresAccessChecksCtor()
        {
            if (_ignoresAccessCtorResolved)
                return _ignoresAccessCtor;

            _ignoresAccessCtorResolved = true;

            // Try the runtime's built-in version first
            var attrType = Type.GetType(
                "System.Runtime.CompilerServices" +
                ".IgnoresAccessChecksToAttribute");
            if (attrType != null)
            {
                _ignoresAccessCtor = attrType.GetConstructor(
                    new[] { typeof(string) });
                if (_ignoresAccessCtor != null) return _ignoresAccessCtor;
            }

            // Create a helper assembly with the attribute type
            try
            {
                var helperAsm = AssemblyBuilder.DefineDynamicAssembly(
                    new AssemblyName("ILGPUIgnoresAccessHelper"),
                    AssemblyBuilderAccess.Run);
                var helperMod = helperAsm.DefineDynamicModule(
                    "ILGPUIgnoresAccessHelper");
                var attrBuilder = helperMod.DefineType(
                    "System.Runtime.CompilerServices" +
                    ".IgnoresAccessChecksToAttribute",
                    TypeAttributes.Public | TypeAttributes.Class,
                    typeof(Attribute));
                attrBuilder.DefineField("AssemblyName", typeof(string),
                    FieldAttributes.Public);
                var ctorBuilder = attrBuilder.DefineConstructor(
                    MethodAttributes.Public,
                    CallingConventions.Standard,
                    new[] { typeof(string) });
                var ctorIl = ctorBuilder.GetILGenerator();
                ctorIl.Emit(OpCodes.Ldarg_0);
                ctorIl.Emit(OpCodes.Call,
                    typeof(Attribute).GetConstructor(
                        BindingFlags.NonPublic | BindingFlags.Instance,
                        null, Type.EmptyTypes, null)!);
                ctorIl.Emit(OpCodes.Ret);
                var bakedAttr = attrBuilder.CreateType()!;
                _ignoresAccessCtor = bakedAttr.GetConstructor(
                    new[] { typeof(string) });
            }
            catch { /* Fallback: no visibility bypass */ }

            return _ignoresAccessCtor;
        }
    }
}
