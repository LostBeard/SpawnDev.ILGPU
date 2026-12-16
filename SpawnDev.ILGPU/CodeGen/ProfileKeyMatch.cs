using System;
using System.Collections.Generic;
using System.Linq;

namespace SpawnDev.ILGPU;

/// <summary>
/// Matches a build-time precompiled shader to a device whose profile key differs only in values the shader does not depend on.
/// </summary>
/// <remarks>
/// A profile key (<see cref="CapabilityProfile.ToCacheKeyString"/>) carries device values: warp width, max threads per group,
/// the storage-buffer limit, the f64 emulation mode, optional WGSL features. A build-time preset cannot know them, so an exact
/// key match never hit a real device (measured 2026-12-11, RTX 4070 Chrome: <c>f64m=Ozaki|warp=32|maxtg=1024|maxsb=0</c> plus
/// <c>wgsl:packed_4x8_integer_dot_product</c>, none of which any preset had). The precompiler therefore regenerates each kernel
/// with each such value changed (<see cref="Dimensions"/>); a value whose change leaves the shader byte-identical is a
/// WILDCARD for that kernel, recorded with the artifact. At runtime the device key and the artifact's key are compared with
/// the artifact's wildcards removed from both (<see cref="Normalize"/>).
/// <para>Wildcard tokens: a key field name (<c>f64m</c>, <c>warp</c>, ...) or <c>feat:</c> plus a feature name.</para>
/// </remarks>
public static class ProfileKeyMatch
{
    /// <summary>
    /// The key with the wildcard fields set to <c>*</c> and the wildcard features removed. Keys without wildcards come back
    /// unchanged, so an artifact without wildcards still needs an exact match.
    /// </summary>
    public static string Normalize(string profileKey, IReadOnlyCollection<string>? wildcards)
    {
        if (wildcards is null || wildcards.Count == 0) return profileKey;
        var parts = profileKey.Split('|');
        for (int i = 0; i < parts.Length; i++)
        {
            int eq = parts[i].IndexOf('=');
            if (eq < 0) continue;
            var name = parts[i][..eq];
            if (name == "feat")
            {
                var features = parts[i][(eq + 1)..].Split(',', StringSplitOptions.RemoveEmptyEntries)
                    .Where(f => !wildcards.Contains("feat:" + f));
                parts[i] = "feat=" + string.Join(',', features);
            }
            else if (wildcards.Contains(name)) parts[i] = name + "=*";
        }
        return string.Join('|', parts);
    }

    /// <summary>True when an artifact built for <paramref name="artifactKey"/> with <paramref name="wildcards"/> serves a device of <paramref name="deviceKey"/>.</summary>
    public static bool Matches(string deviceKey, string artifactKey, IReadOnlyCollection<string>? wildcards) =>
        deviceKey == artifactKey || Normalize(deviceKey, wildcards) == Normalize(artifactKey, wildcards);

    /// <summary>A device value the precompiler varies, the wildcard tokens it covers, and the profiles to try for it.</summary>
    public sealed record Dimension(string Name, string[] Tokens, Func<CapabilityProfile, IEnumerable<CapabilityProfile>> Alternatives);

    /// <summary>
    /// The device values varied for a WebGPU profile (other backends keep exact matching). <c>f16</c> and <c>subgroups</c>
    /// are varied only to find kernels that do not depend on them (the preset list decides which values are shipped).
    /// </summary>
    public static IReadOnlyList<Dimension> Dimensions(CapabilityProfile p)
    {
        if (p.Backend != global::ILGPU.Runtime.AcceleratorType.WebGPU) return Array.Empty<Dimension>();
        const string guard = WebGPU.Backend.WebGPUBackend.F64GuardedFeature;
        const string apple = WebGPU.Backend.WebGPUBackend.AppleGuardFeature;
        const string pdot = WebGPU.Backend.WebGPUBackend.PackedInt8DotLanguageFeature;
        return new[]
        {
            // Ieee too: an app compiles kernels inside F64EmulationScope.Use(Ieee) (Codecs' libwebp-exact VP8L encoder, Geordi)
            new Dimension("f64m", new[] { "f64m" }, b => new[] { F64EmulationMode.Dekker, F64EmulationMode.Ozaki, F64EmulationMode.Ieee }.Where(m => m != b.Float64Mode).Select(m => With(b, f64Mode: m))),
            new Dimension("f64guard", new[] { "feat:" + guard }, b => new[] { With(b, toggleFeature: guard) }),
            new Dimension("appleloops", new[] { "feat:" + apple }, b => new[] { With(b, toggleFeature: apple) }),
            new Dimension("packeddot", new[] { "feat:" + pdot }, b => new[] { With(b, toggleFeature: pdot) }),
            new Dimension("maxtg", new[] { "maxtg" }, b => new[] { 256, 1024 }.Where(v => v != b.MaxNumThreadsPerGroup).Select(v => With(b, maxThreads: v))),
            new Dimension("warp", new[] { "warp" }, b => new[] { 1, 32, 64 }.Where(v => v != b.WarpSize).Select(v => With(b, warp: v))),
            new Dimension("maxsb", new[] { "maxsb" }, b => new[] { 0, 8, 10 }.Where(v => v != b.MaxStorageBufferBindings).Select(v => With(b, maxBindings: v))),
            // the APP's context, which a library cannot know (SpawnGen runs Codecs' kernels on ML's context, which enables
            // contraction: every Codecs shader missed on ctx:fpcontract, Lore 2026-12-11 RTX 2060)
            new Dimension("fpcontract", new[] { "feat:ctx:fpcontract" }, b => new[] { With(b, toggleFeature: "ctx:fpcontract") }),
            new Dimension("f16", new[] { "f16n", "feat:shader-f16" }, b => new[] { With(b, f16: !b.Float16Native) }),
            new Dimension("subgroups", new[] { "sg", "warp", "feat:subgroups" }, b => new[] { With(b, subgroups: !b.SubGroups) }),
        };
    }

    /// <summary>A copy of <paramref name="b"/> with the given values changed.</summary>
    public static CapabilityProfile With(CapabilityProfile b, F64EmulationMode? f64Mode = null, string? toggleFeature = null,
        int? maxThreads = null, int? warp = null, int? maxBindings = null, bool? f16 = null, bool? subgroups = null,
        IEnumerable<string>? addFeatures = null)
    {
        var features = new HashSet<string>(b.EnabledFeatures, StringComparer.Ordinal);
        if (addFeatures is not null) features.UnionWith(addFeatures);
        if (toggleFeature is not null && !features.Remove(toggleFeature)) features.Add(toggleFeature);
        if (f16 is bool h) { if (h) features.Add("shader-f16"); else features.Remove("shader-f16"); }
        if (subgroups is bool s) { if (s) features.Add("subgroups"); else features.Remove("subgroups"); }
        bool sg = subgroups ?? b.SubGroups;
        return new CapabilityProfile
        {
            Backend = b.Backend,
            Name = b.Name,
            SchemaVersion = b.SchemaVersion,
            Float16Native = f16 ?? b.Float16Native,
            Float64Native = b.Float64Native,
            Float64Mode = f64Mode ?? b.Float64Mode,
            Int64Native = b.Int64Native,
            SubGroups = sg,
            WarpSize = warp ?? (subgroups is null ? b.WarpSize : sg ? 32 : 1),
            MaxNumThreadsPerGroup = maxThreads ?? b.MaxNumThreadsPerGroup,
            MaxStorageBufferBindings = maxBindings ?? b.MaxStorageBufferBindings,
            EnabledFeatures = features,
        };
    }
}
