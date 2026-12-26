using System;
using System.Numerics;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // System.Numerics in kernels: .NET computes these types with the vector instructions of the processor, so that not even `new Vector3(x, y, z)` compiled. Each function below runs in a kernel and,
    // as .NET's own code, on the host.
    public abstract partial class BackendTestBase
    {
        const int NumericsInputs = 24, NumericsItems = 12;

        static readonly string[] NumericsNames2 = { "new, + and *", "- and /", "scalars", "negate, one, unit", "Dot, lengths", "distances", "Normalize", "Min, Max", "Clamp", "Lerp", "Reflect", "Abs, SquareRoot", "3x2", "4x4", "quaternion", "comparisons", "index", "Sin, Cos, Exp" };
        static Vector4 Numerics2(int op, Vector2 a, Vector2 b, float t, Quaternion q)
        {
            switch (op)
            {
                case 0: { var r = new Vector2(a.X, 2) + new Vector2(t) * b; return new Vector4(r, 1, 2); }
                case 1: { var r = (a - b) / new Vector2(2, 4); return new Vector4(r.X, r.Y, a.X, 0); }
                case 2: { var r = 2 * a + b * t - b / 8; return new Vector4(r, 0, 0); }
                case 3: { var r = -a + Vector2.One + Vector2.UnitY; return new Vector4(r, Vector2.Zero.X, 0); }
                case 4: return new Vector4(Vector2.Dot(a, b), a.Length(), a.LengthSquared(), 0);
                case 5: return new Vector4(Vector2.Distance(a, b), Vector2.DistanceSquared(a, b), 0, 0);
                case 6: return new Vector4(Vector2.Normalize(a), 0, 0);
                case 7: return new Vector4(Vector2.Min(a, b), Vector2.Max(a, b).X, Vector2.Max(a, b).Y);
                case 8: return new Vector4(Vector2.Clamp(a, new Vector2(-1), new Vector2(1, 0.5f)), 0, 0);
                case 9: return new Vector4(Vector2.Lerp(a, b, t), 0, 0);
                case 10: return new Vector4(Vector2.Reflect(a, Vector2.Normalize(b)), 0, 0);
                case 11: return new Vector4(Vector2.Abs(a), Vector2.SquareRoot(Vector2.Abs(b)).X, 0);
                case 12:
                    {
                        var m = Matrix3x2.CreateScale(a) * Matrix3x2.CreateTranslation(b.X, t); m.Translation += new Vector2(1, 2);
                        bool possible = Matrix3x2.Invert(new Matrix3x2(2, a.X, 0, 3, b.X, b.Y), out var inverse); var r = Vector2.Transform(b, m) + Vector2.TransformNormal(b, inverse);
                        return new Vector4(r, m.GetDeterminant(), possible ? 1 : 0);
                    }
                case 13: return new Vector4(Vector2.Transform(a, Matrix4x4.CreateRotationZ(t)), Vector2.TransformNormal(a, Matrix4x4.CreateTranslation(1, 2, 3)).X, 0);
                case 14: return new Vector4(Vector2.Transform(a, q), 0, 0);
                case 15: return new Vector4(a == b ? 1 : 0, a != b ? 1 : 0, a == new Vector2(a.X, a.Y) ? 1 : 0, a.Equals(a) ? 1 : 0);
                case 16: { var r = a; r[1] = t; return new Vector4(r[0], r[1], a[1], 0); }
                default: { var r = Vector2.Sin(a) + Vector2.Cos(b); return new Vector4(r, Vector2.Exp(a * 0.25f).X, Vector2.Truncate(a).Y); }
            }
        }

        static readonly string[] NumericsNames3 = { "new, + and *", "- and /", "scalars", "constants", "Dot, lengths", "distances", "Normalize", "Cross", "Min, Max", "Clamp", "Lerp", "Reflect", "4x4", "normal by 4x4", "quaternion", "comparisons", "index", "+=, fields", "structure", "Plane" };
        static Vector4 Numerics3(int op, Vector3 a, Vector3 b, float t, Quaternion q)
        {
            switch (op)
            {
                case 0: return new Vector4(new Vector3(a.X, 2, t) + new Vector3(t) * b, 1);
                case 1: return new Vector4((a - b) / new Vector3(new Vector2(2, 4), 5), 0);
                case 2: return new Vector4(2 * a + b * t - b / 8, 0);
                case 3: return new Vector4(-Vector3.One + Vector3.UnitX * 2 + Vector3.UnitY * 3 + Vector3.UnitZ * 4 + Vector3.Zero, 0);
                case 4: return new Vector4(Vector3.Dot(a, b), a.Length(), b.LengthSquared(), 0);
                case 5: return new Vector4(Vector3.Distance(a, b), Vector3.DistanceSquared(a, b), 0, 0);
                case 6: return new Vector4(Vector3.Normalize(a), 0);
                case 7: return new Vector4(Vector3.Cross(a, b), 0);
                case 8: return new Vector4(Vector3.Min(a, b) + 10 * Vector3.Max(a, b), 0);
                case 9: return new Vector4(Vector3.Clamp(a, new Vector3(-1), new Vector3(1, 0.5f, 0)), 0);
                case 10: return new Vector4(Vector3.Lerp(a, b, t), 0);
                case 11: return new Vector4(Vector3.Reflect(a, Vector3.Normalize(b)), 0);
                case 12: return new Vector4(Vector3.Transform(a, Matrix4x4.CreateTranslation(b)), 0);
                case 13: return new Vector4(Vector3.TransformNormal(a, Matrix4x4.CreateRotationX(t)) + Vector3.TransformNormal(b, Matrix4x4.CreateRotationY(t)), 0);
                case 14: return new Vector4(Vector3.Transform(a, q), 0);
                case 15: return new Vector4(a == b ? 1 : 0, a != b ? 1 : 0, a == new Vector3(a.X, a.Y, a.Z) ? 1 : 0, b.Equals(b) ? 1 : 0);
                case 16: { var r = a; r[2] = t; return new Vector4(r[0], r[1], r[2], a[2]); }
                case 17: { var r = Vector3.Zero; for (int i = 0; i < 4; i++) { r += a * i; r.Y -= t; } return new Vector4(r, 0); }
                case 18: { var s = new NumericsPair { P = a, V = b }; s.P += s.V * t; s.V.Z = 7; return new Vector4(s.P, s.V.Z + s.V.X); }
                default:
                    {
                        var p = Plane.Normalize(new Plane(a, t)); var v = Plane.CreateFromVertices(a, b, new Vector3(5, -6, 7));
                        return new Vector4(Plane.DotCoordinate(p, b), Plane.DotNormal(p, b), v.D, v.Normal.Z);
                    }
            }
        }
        public struct NumericsPair { public Vector3 P, V; }

        // Four kernels: with all 19 operations in one, the test took 54 s on WebGL with an i7-4770 (a cold shader cache), over the limit of 30 s
        static readonly string[] NumericsNames4 = { "new, + and *", "- and /", "Dot, Length", "Normalize", "Lerp, Min, Max", "conversions", "comparisons, index" };
        static Vector4 Numerics4(int op, Vector4 a, Vector4 b, float t, Quaternion q)
        {
            var p = Quaternion.Normalize(new Quaternion(b.X, b.Y, b.Z, b.W));
            switch (op)
            {
                case 0: return new Vector4(a.X, 2, t, 4) + new Vector4(t) * b + new Vector4(new Vector2(1, 2), 3, 4);
                case 1: return (a - b) / 4 - b / new Vector4(1, 2, 4, 8) + 2 * a - -b;
                case 2: return new Vector4(Vector4.Dot(a, b), a.Length(), Vector4.Distance(a, b), b.LengthSquared());
                case 3: return Vector4.Normalize(a);
                case 4: return Vector4.Lerp(a, b, t) + 10 * Vector4.Min(a, b) + 100 * Vector4.Max(a, b);
                case 5: return a.AsVector3().AsVector4() + b.AsVector2().AsVector4() * 2 + new Plane(a.AsVector3(), t).AsVector4() + p.AsVector4() + b.AsQuaternion().AsVector4().WithElement(1, a.GetElement(3));
                default: { var r = a; r[3] = t; return new Vector4(a == b ? 1 : 0, a != b ? 1 : 0, r[3], a[2]) + (q == Quaternion.Identity ? Vector4.One : Vector4.Zero); }
            }
        }
        static readonly string[] NumericsNamesM = { "4x4 product", "Invert", "Transpose, determinant", "sums of 4x4", "LookAt" };
        static Vector4 NumericsM(int op, Vector4 a, Vector4 b, float t, Quaternion q)
        {
            switch (op)
            {
                case 0: return Vector4.Transform(a, NumericsMatrix(a, b) * NumericsMatrix(b, a));
                case 1: { bool possible = Matrix4x4.Invert(NumericsMatrix(a, b), out var inverse); return Vector4.Transform(b, inverse) + new Vector4(possible ? 100 : 0); }
                case 2: { var m = NumericsMatrix(a, b); return new Vector4(m.GetDeterminant() * 0.01f, 0, 0, 0) + Vector4.Transform(a, Matrix4x4.Transpose(m)); }
                case 3: return Vector4.Transform(a, NumericsMatrix(a, b) + Matrix4x4.Identity * t - NumericsMatrix(b, a));
                default: return Vector4.Transform(a, Matrix4x4.CreateLookAt(new Vector3(a.X, a.Y, 9), new Vector3(b.X, b.Y, b.Z), Vector3.UnitY));
            }
        }
        static readonly string[] NumericsNamesQ = { "quaternion product", "Slerp", "Lerp of quaternions", "Inverse, Divide" };
        static readonly string[] NumericsNamesR = { "yaw, pitch, roll", "rotation matrix and back", "axis and angle" };
        static Vector4 NumericsQ(int op, Vector4 a, Vector4 b, float t, Quaternion q)
        {
            var p = Quaternion.Normalize(new Quaternion(b.X, b.Y, b.Z, b.W));
            switch (op)
            {
                case 0: return NumericsVector(q * p + p * t - Quaternion.Concatenate(q, p));
                case 1: return NumericsVector(Quaternion.Slerp(q, p, t));
                case 2: return NumericsVector(Quaternion.Lerp(q, p, t));
                default: return NumericsVector(Quaternion.Inverse(new Quaternion(a.X, a.Y, a.Z, a.W)) + q / p + Quaternion.Conjugate(q));
            }
        }
        static Vector4 NumericsR(int op, Vector4 a, Vector4 b, float t, Quaternion q)
        {
            switch (op)
            {
                case 0: return NumericsVector(Quaternion.CreateFromYawPitchRoll(a.X, t, b.Y));
                case 1: return Vector4.Transform(a, Matrix4x4.CreateFromQuaternion(Quaternion.CreateFromRotationMatrix(Matrix4x4.CreateFromQuaternion(q))));
                default: return NumericsVector(Quaternion.CreateFromAxisAngle(Vector3.UnitY, t)) + Vector4.Transform(a, Matrix4x4.CreateFromAxisAngle(Vector3.UnitZ, t) * Matrix4x4.CreateScale(2));
            }
        }
        static Vector4 NumericsVector(Quaternion q) => new Vector4(q.X, q.Y, q.Z, q.W);
        static Matrix4x4 NumericsMatrix(Vector4 a, Vector4 b) => new Matrix4x4(4, a.X, a.Y, a.Z, b.X, 5, b.Y, b.Z, a.W, b.W, 6, a.X, 1, 2, a.Y, 7);

        static float NumericsInput(int i) => (i * 37 % 23 - 11) * 0.25f + 0.0625f * i / 16;
        static void NumericsArguments(int i, out Vector4 a, out Vector4 b, out float t, out Quaternion q)
        {
            int k = i % NumericsInputs;
            a = new Vector4(NumericsInput(k), NumericsInput(k + 5), NumericsInput(k + 9), NumericsInput(k + 14)); b = new Vector4(NumericsInput(k + 2), NumericsInput(k + 7), NumericsInput(k + 12), NumericsInput(k + 17));
            t = (k % 9) * 0.125f; q = Quaternion.Normalize(new Quaternion(NumericsInput(k + 3), NumericsInput(k + 4), NumericsInput(k + 6), 1.5f));
        }
        static void NumericsKernel2(Index1D i, ArrayView<Vector4> o) { NumericsArguments(i.X / NumericsNamesMax, out var a, out var b, out float t, out var q); o[i] = Numerics2(i.X % NumericsNamesMax, new Vector2(a.X, a.Y), new Vector2(b.X, b.Y), t, q); }
        static void NumericsKernel3(Index1D i, ArrayView<Vector4> o) { NumericsArguments(i.X / NumericsNamesMax, out var a, out var b, out float t, out var q); o[i] = Numerics3(i.X % NumericsNamesMax, new Vector3(a.X, a.Y, a.Z), new Vector3(b.X, b.Y, b.Z), t, q); }
        static void NumericsKernel4(Index1D i, ArrayView<Vector4> o) { NumericsArguments(i.X / NumericsNamesMax, out var a, out var b, out float t, out var q); o[i] = Numerics4(i.X % NumericsNamesMax, a, b, t, q); }
        static void NumericsKernelM(Index1D i, ArrayView<Vector4> o) { NumericsArguments(i.X / NumericsNamesMax, out var a, out var b, out float t, out var q); o[i] = NumericsM(i.X % NumericsNamesMax, a, b, t, q); }
        static void NumericsKernelQ(Index1D i, ArrayView<Vector4> o) { NumericsArguments(i.X / NumericsNamesMax, out var a, out var b, out float t, out var q); o[i] = NumericsQ(i.X % NumericsNamesMax, a, b, t, q); }
        static void NumericsKernelR(Index1D i, ArrayView<Vector4> o) { NumericsArguments(i.X / NumericsNamesMax, out var a, out var b, out float t, out var q); o[i] = NumericsR(i.X % NumericsNamesMax, a, b, t, q); }
        const int NumericsNamesMax = 20;

        async Task NumericsCompare(Accelerator accelerator, string[] names, Action<Index1D, ArrayView<Vector4>> kernel, Func<int, Vector4> host)
        {
            const int n = NumericsItems * NumericsNamesMax; using var o = accelerator.Allocate1D<Vector4>(n); accelerator.LoadAutoGroupedStreamKernel(kernel)(n, o.View); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<Vector4>(); var wrong = new System.Text.StringBuilder(); int last = -1;
            for (int i = 0; i < n; i++)
            {
                int op = i % NumericsNamesMax; if (op >= names.Length || op == last) continue;
                var w = host(i); var g = got[i]; float allowed = 4e-5f * (4 + w.Length());
                if (!(Math.Abs(w.X - g.X) <= allowed && Math.Abs(w.Y - g.Y) <= allowed && Math.Abs(w.Z - g.Z) <= allowed && Math.Abs(w.W - g.W) <= allowed)) { wrong.Append($" {names[op]}, input {i / NumericsNamesMax}: {g}, .NET {w};"); last = op; }
            }
            if (wrong.Length > 0) throw new Exception(wrong.ToString());
        }

        [TestMethod]
        public async Task Numerics_Vector2_LikeDotNet() => await RunTest(async accelerator => await NumericsCompare(accelerator, NumericsNames2, NumericsKernel2, i =>
        {
            NumericsArguments(i / NumericsNamesMax, out var a, out var b, out float t, out var q); return Numerics2(i % NumericsNamesMax, new Vector2(a.X, a.Y), new Vector2(b.X, b.Y), t, q);
        }));

        [TestMethod]
        public async Task Numerics_Vector3_LikeDotNet() => await RunTest(async accelerator => await NumericsCompare(accelerator, NumericsNames3, NumericsKernel3, i =>
        {
            NumericsArguments(i / NumericsNamesMax, out var a, out var b, out float t, out var q); return Numerics3(i % NumericsNamesMax, new Vector3(a.X, a.Y, a.Z), new Vector3(b.X, b.Y, b.Z), t, q);
        }));

        [TestMethod]
        public async Task Numerics_Vector4_LikeDotNet() => await RunTest(async accelerator => await NumericsCompare(accelerator, NumericsNames4, NumericsKernel4, i =>
        {
            NumericsArguments(i / NumericsNamesMax, out var a, out var b, out float t, out var q); return Numerics4(i % NumericsNamesMax, a, b, t, q);
        }));

        [TestMethod]
        public async Task Numerics_Matrix4x4_LikeDotNet() => await RunTest(async accelerator => await NumericsCompare(accelerator, NumericsNamesM, NumericsKernelM, i =>
        {
            NumericsArguments(i / NumericsNamesMax, out var a, out var b, out float t, out var q); return NumericsM(i % NumericsNamesMax, a, b, t, q);
        }));

        [TestMethod]
        public async Task Numerics_Quaternion_LikeDotNet() => await RunTest(async accelerator => await NumericsCompare(accelerator, NumericsNamesQ, NumericsKernelQ, i =>
        {
            NumericsArguments(i / NumericsNamesMax, out var a, out var b, out float t, out var q); return NumericsQ(i % NumericsNamesMax, a, b, t, q);
        }));

        [TestMethod]
        public async Task Numerics_Rotations_LikeDotNet() => await RunTest(async accelerator => await NumericsCompare(accelerator, NumericsNamesR, NumericsKernelR, i =>
        {
            NumericsArguments(i / NumericsNamesMax, out var a, out var b, out float t, out var q); return NumericsR(i % NumericsNamesMax, a, b, t, q);
        }));

        static void NumericsViewKernel(Index1D i, ArrayView<Vector3> positions, ArrayView<Vector3> velocities, Matrix4x4 world, float step)
        {
            velocities[i] *= 0.5f; positions[i] += velocities[i] * step; if (positions[i].Length() > 8) positions[i] = Vector3.Normalize(positions[i]) * 8; positions[i] = Vector3.Transform(positions[i], world);
        }

        /// <summary>The usual kernel: vectors in buffers, changed in place, a matrix as a parameter.</summary>
        [TestMethod]
        public async Task Numerics_InBuffers_WithAMatrixParameter() => await RunTest(async accelerator =>
        {
            const int n = 100; var p = new Vector3[n]; var v = new Vector3[n]; var world = Matrix4x4.CreateFromYawPitchRoll(0.3f, -0.5f, 0.9f) * Matrix4x4.CreateTranslation(1, -2, 3);
            for (int i = 0; i < n; i++) { p[i] = new Vector3(i * 0.125f, 3 - i * 0.0625f, i % 7); v[i] = new Vector3(1, i % 5, -2); }
            using var ps = accelerator.Allocate1D(p); using var vs = accelerator.Allocate1D(v);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<Vector3>, ArrayView<Vector3>, Matrix4x4, float>(NumericsViewKernel)(n, ps.View, vs.View, world, 0.25f); await accelerator.SynchronizeAsync();
            var gp = await ps.CopyToHostAsync<Vector3>(); var gv = await vs.CopyToHostAsync<Vector3>();
            for (int i = 0; i < n; i++)
            {
                v[i] *= 0.5f; p[i] += v[i] * 0.25f; if (p[i].Length() > 8) p[i] = Vector3.Normalize(p[i]) * 8; p[i] = Vector3.Transform(p[i], world);
                if (gv[i] != v[i] || !((gp[i] - p[i]).Length() < 1e-4f)) throw new Exception($"item {i}: {gp[i]}, {gv[i]}, .NET {p[i]}, {v[i]}");
            }
        });
    }
}
