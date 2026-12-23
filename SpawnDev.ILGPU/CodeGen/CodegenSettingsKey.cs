using System.Collections.Generic;
using global::ILGPU;

namespace SpawnDev.ILGPU;

/// <summary>
/// The generated-code inputs a <see cref="CapabilityProfile"/> does not carry as fields, folded into its
/// <see cref="CapabilityProfile.EnabledFeatures"/> so the shader-artifact cache key (which includes that set) changes
/// whenever they do. The artifact cache is PROCESS-wide: two contexts, or one context before and after a backend switch
/// changes, must never be served each other's code (global Rule 1: the key must fully determine the generated code).
/// </summary>
/// <remarks>
/// Only NON-default values are added, so a default context produces exactly the profile it produced before these entries
/// existed: build-time precompiled manifests (keyed by the static <see cref="CapabilityProfiles"/>, which carry none) keep
/// matching default contexts, and a non-default context misses them, as it must.
/// </remarks>
internal static class CodegenSettingsKey
{
    /// <summary>The entry of a context whose <see cref="StaticFieldMode"/> is not the default.</summary>
    public const string StaticFieldsPrefix = "ctx:static=";

    /// <summary>
    /// Adds the context properties that change the IR, and so the generated code, of every kernel: optimization level,
    /// inlining, math mode, floating-point contraction, static field and array modes, debug symbols, assertions and IO.
    /// Defaults are the values a context has after <c>ContextProperties.InstantiateProperties</c> (debug symbols Auto
    /// resolves to Disabled without a debugger).
    /// </summary>
    public static void AddContextSettings(Context context, ISet<string> features)
    {
        var p = context.Properties;
        if (p.OptimizationLevel != OptimizationLevel.O2) features.Add("ctx:opt=" + p.OptimizationLevel);
        if (p.InliningMode != InliningMode.Default) features.Add("ctx:inline=" + p.InliningMode);
        if (p.MathMode != MathMode.Default) features.Add("ctx:math=" + p.MathMode);
        if (p.FloatingPointContraction) features.Add("ctx:fpcontract");
        if (p.StaticFieldMode != StaticFieldMode.Default) features.Add(StaticFieldsPrefix + p.StaticFieldMode);
        if (p.ArrayMode != ArrayMode.Default) features.Add("ctx:array=" + p.ArrayMode);
        if (p.DebugSymbolsMode != DebugSymbolsMode.Disabled) features.Add("ctx:debugsym=" + p.DebugSymbolsMode);
        if (p.EnableAssertions) features.Add("ctx:assert");
        if (p.EnableIOOperations) features.Add("ctx:io");
        if (p.ForceDebuggingOfOptimizedKernels) features.Add("ctx:forcedebug");
    }

    /// <summary>
    /// The reverse of <see cref="AddContextSettings"/>: applies a profile's <c>ctx:</c> entries to a context being built, so
    /// offline generation (ShaderCompiler, the build-time precompiler) produces what a runtime context with those settings
    /// produces (ML's context enables floating-point contraction, which changes the WGSL; Tuvok 2026-12-11: every ML
    /// precompiled shader missed on `ctx:fpcontract` until the precompiler generated with it). An entry this cannot apply
    /// throws: generating with a different context than the key claims would ship wrong shaders.
    /// </summary>
    public static void ApplyContextSettings(Context.Builder b, IEnumerable<string> features)
    {
        bool assertions = false, io = false, forceDebug = false, verify = false;
        DebugSymbolsMode? debugSymbols = null;
        foreach (var f in features)
        {
            if (!f.StartsWith("ctx:", System.StringComparison.Ordinal)) continue;
            var token = f[4..];
            int eq = token.IndexOf('=');
            string name = eq < 0 ? token : token[..eq], value = eq < 0 ? "" : token[(eq + 1)..];
            switch (name)
            {
                case "opt": b.Optimize(System.Enum.Parse<OptimizationLevel>(value)); break;
                case "inline": b.Inlining(System.Enum.Parse<InliningMode>(value)); break;
                case "math": b.Math(System.Enum.Parse<MathMode>(value)); break;
                case "fpcontract": b.EnableFloatingPointContraction(); break;
                case "static": b.StaticFields(System.Enum.Parse<StaticFieldMode>(value)); break;
                case "array": b.Arrays(System.Enum.Parse<ArrayMode>(value)); break;
                case "debugsym": debugSymbols = System.Enum.Parse<DebugSymbolsMode>(value); break;
                case "assert": assertions = true; break;
                case "io": io = true; break;
                case "forcedebug": forceDebug = true; break;
                // no setting of the key: it checks the IR after every pass and changes no code
                case "verify": verify = true; break;
                default: throw new System.NotSupportedException($"Unknown context setting '{f}' in a capability profile (known: opt=, inline=, math=, fpcontract, static=, array=, debugsym=, assert, io, forcedebug, verify).");
            }
        }
        if (assertions || io || forceDebug || verify || debugSymbols is not null)
            b.DebugConfig(assertions, io, debugSymbols ?? DebugSymbolsMode.Disabled, forceDebug, verify);
    }
}
