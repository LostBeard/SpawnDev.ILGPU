// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: NumericsRemappings.Generated.tt/NumericsRemappings.Generated.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace ILGPU.Frontend.Intrinsic
{
    // Generated from NumericsRemappings.Generated.tt, see NumericsRemappings.cs
    static partial class NumericsRemappings
    {
        /// <summary>What kernels run for the members of <see cref="Vector2"/>.</summary>
        internal static partial class OfVector2
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Create(float x, float y)
            {
                Vector2 result = default;
                result.X = x;
                result.Y = y;
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Create(float value) =>
                Create(value, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Vector2 self,
                float x,
                float y)
            {
                self.X = x;
                self.Y = y;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(ref Vector2 self, float value) =>
                Construct(ref self, value, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_Zero() => Create(0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_One() => Create(1.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_E() => Create(MathF.E);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_Pi() => Create(MathF.PI);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_Tau() => Create(MathF.Tau);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_Epsilon() => Create(float.Epsilon);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_NaN() => Create(float.NaN);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_NegativeZero() => Create(-0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_NegativeInfinity() => Create(float.NegativeInfinity);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_PositiveInfinity() => Create(float.PositiveInfinity);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_UnitX() =>
                Create(1.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_UnitY() =>
                Create(0.0f, 1.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Abs(Vector2 value) =>
                Create(
                    MathF.Abs(value.X),
                    MathF.Abs(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 SquareRoot(Vector2 value) =>
                Create(
                    MathF.Sqrt(value.X),
                    MathF.Sqrt(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Sin(Vector2 value) =>
                Create(
                    MathF.Sin(value.X),
                    MathF.Sin(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Cos(Vector2 value) =>
                Create(
                    MathF.Cos(value.X),
                    MathF.Cos(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Exp(Vector2 value) =>
                Create(
                    MathF.Exp(value.X),
                    MathF.Exp(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Log(Vector2 value) =>
                Create(
                    MathF.Log(value.X),
                    MathF.Log(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Log2(Vector2 value) =>
                Create(
                    MathF.Log2(value.X),
                    MathF.Log2(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Round(Vector2 value) =>
                Create(
                    MathF.Round(value.X),
                    MathF.Round(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Truncate(Vector2 value) =>
                Create(
                    MathF.Truncate(value.X),
                    MathF.Truncate(value.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 DegreesToRadians(Vector2 value) =>
                Create(
                    value.X * (MathF.PI / 180.0f),
                    value.Y * (MathF.PI / 180.0f));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 RadiansToDegrees(Vector2 value) =>
                Create(
                    value.X * (180.0f / MathF.PI),
                    value.Y * (180.0f / MathF.PI));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Negate(Vector2 value) =>
                Create(
                    -value.X,
                    -value.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_UnaryNegation(Vector2 value) =>
                Create(
                    -value.X,
                    -value.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Add(Vector2 left, Vector2 right) =>
                Create(
                    left.X + right.X,
                    left.Y + right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_Addition(Vector2 left, Vector2 right) =>
                Create(
                    left.X + right.X,
                    left.Y + right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Subtract(Vector2 left, Vector2 right) =>
                Create(
                    left.X - right.X,
                    left.Y - right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_Subtraction(Vector2 left, Vector2 right) =>
                Create(
                    left.X - right.X,
                    left.Y - right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Multiply(Vector2 left, Vector2 right) =>
                Create(
                    left.X * right.X,
                    left.Y * right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_Multiply(Vector2 left, Vector2 right) =>
                Create(
                    left.X * right.X,
                    left.Y * right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Divide(Vector2 left, Vector2 right) =>
                Create(
                    left.X / right.X,
                    left.Y / right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_Division(Vector2 left, Vector2 right) =>
                Create(
                    left.X / right.X,
                    left.Y / right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Min(Vector2 left, Vector2 right) =>
                Create(
                    MathF.Min(left.X, right.X),
                    MathF.Min(left.Y, right.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Max(Vector2 left, Vector2 right) =>
                Create(
                    MathF.Max(left.X, right.X),
                    MathF.Max(left.Y, right.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 MinNative(Vector2 left, Vector2 right) =>
                Create(
                    left.X < right.X ? left.X : right.X,
                    left.Y < right.Y ? left.Y : right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 MaxNative(Vector2 left, Vector2 right) =>
                Create(
                    left.X > right.X ? left.X : right.X,
                    left.Y > right.Y ? left.Y : right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 CopySign(Vector2 left, Vector2 right) =>
                Create(
                    MathF.CopySign(left.X, right.X),
                    MathF.CopySign(left.Y, right.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Multiply(Vector2 left, float right) =>
                Create(
                    left.X * right,
                    left.Y * right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_Multiply(Vector2 left, float right) =>
                Create(
                    left.X * right,
                    left.Y * right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Divide(Vector2 left, float right) =>
                Create(
                    left.X / right,
                    left.Y / right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_Division(Vector2 left, float right) =>
                Create(
                    left.X / right,
                    left.Y / right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Multiply(float left, Vector2 right) =>
                Create(
                    left * right.X,
                    left * right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 op_Multiply(float left, Vector2 right) =>
                Create(
                    left * right.X,
                    left * right.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Clamp(
                Vector2 first,
                Vector2 second,
                Vector2 third) =>
                Create(
                    MathF.Min(MathF.Max(first.X, second.X), third.X),
                    MathF.Min(MathF.Max(first.Y, second.Y), third.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 FusedMultiplyAdd(
                Vector2 first,
                Vector2 second,
                Vector2 third) =>
                Create(
                    MathF.FusedMultiplyAdd(first.X, second.X, third.X),
                    MathF.FusedMultiplyAdd(first.Y, second.Y, third.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 MultiplyAddEstimate(
                Vector2 first,
                Vector2 second,
                Vector2 third) =>
                Create(
                    float.MultiplyAddEstimate(first.X, second.X, third.X),
                    float.MultiplyAddEstimate(first.Y, second.Y, third.Y));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Lerp(
                Vector2 first,
                Vector2 second,
                Vector2 third) =>
                Create(
                    first.X * (1.0f - third.X) + second.X * third.X,
                    first.Y * (1.0f - third.Y) + second.Y * third.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Lerp(Vector2 first, Vector2 second, float amount) =>
                Create(
                    first.X * (1.0f - amount) + second.X * amount,
                    first.Y * (1.0f - amount) + second.Y * amount);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static (Vector2 Sin, Vector2 Cos) SinCos(Vector2 value) =>
                (Sin(value), Cos(value));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Dot(Vector2 left, Vector2 right) =>
                left.X * right.X +
                left.Y * right.Y;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float LengthSquared(ref Vector2 self) => Dot(self, self);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Length(ref Vector2 self) => MathF.Sqrt(Dot(self, self));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float DistanceSquared(Vector2 left, Vector2 right)
            {
                var difference = op_Subtraction(left, right);
                return Dot(difference, difference);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Distance(Vector2 left, Vector2 right) =>
                MathF.Sqrt(DistanceSquared(left, right));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Normalize(Vector2 value) =>
                op_Division(value, MathF.Sqrt(Dot(value, value)));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Reflect(Vector2 vector, Vector2 normal) =>
                op_Subtraction(
                    vector,
                    op_Multiply(normal, 2.0f * Dot(vector, normal)));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Equality(Vector2 left, Vector2 right) =>
                left.X == right.X &
                left.Y == right.Y;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Inequality(Vector2 left, Vector2 right) =>
                !op_Equality(left, right);

            /// <summary>Unlike the operator it takes two NaN for equal.</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Equals(ref Vector2 self, Vector2 other) =>
                AreEqual(self.X, other.X) &
                AreEqual(self.Y, other.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float get_Item(ref Vector2 self, int index) =>
                index == 0 ? self.X : self.Y;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void set_Item(ref Vector2 self, int index, float value)
            {
                self.X = index == 0 ? value : self.X;
                self.Y = index == 1 ? value : self.Y;
            }
        }

        /// <summary>What kernels run for the members of <see cref="Vector3"/>.</summary>
        internal static partial class OfVector3
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Create(float x, float y, float z)
            {
                Vector3 result = default;
                result.X = x;
                result.Y = y;
                result.Z = z;
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Create(float value) =>
                Create(value, value, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Vector3 self,
                float x,
                float y,
                float z)
            {
                self.X = x;
                self.Y = y;
                self.Z = z;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(ref Vector3 self, float value) =>
                Construct(ref self, value, value, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_Zero() => Create(0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_One() => Create(1.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_E() => Create(MathF.E);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_Pi() => Create(MathF.PI);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_Tau() => Create(MathF.Tau);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_Epsilon() => Create(float.Epsilon);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_NaN() => Create(float.NaN);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_NegativeZero() => Create(-0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_NegativeInfinity() => Create(float.NegativeInfinity);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_PositiveInfinity() => Create(float.PositiveInfinity);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_UnitX() =>
                Create(1.0f, 0.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_UnitY() =>
                Create(0.0f, 1.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_UnitZ() =>
                Create(0.0f, 0.0f, 1.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Abs(Vector3 value) =>
                Create(
                    MathF.Abs(value.X),
                    MathF.Abs(value.Y),
                    MathF.Abs(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 SquareRoot(Vector3 value) =>
                Create(
                    MathF.Sqrt(value.X),
                    MathF.Sqrt(value.Y),
                    MathF.Sqrt(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Sin(Vector3 value) =>
                Create(
                    MathF.Sin(value.X),
                    MathF.Sin(value.Y),
                    MathF.Sin(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Cos(Vector3 value) =>
                Create(
                    MathF.Cos(value.X),
                    MathF.Cos(value.Y),
                    MathF.Cos(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Exp(Vector3 value) =>
                Create(
                    MathF.Exp(value.X),
                    MathF.Exp(value.Y),
                    MathF.Exp(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Log(Vector3 value) =>
                Create(
                    MathF.Log(value.X),
                    MathF.Log(value.Y),
                    MathF.Log(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Log2(Vector3 value) =>
                Create(
                    MathF.Log2(value.X),
                    MathF.Log2(value.Y),
                    MathF.Log2(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Round(Vector3 value) =>
                Create(
                    MathF.Round(value.X),
                    MathF.Round(value.Y),
                    MathF.Round(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Truncate(Vector3 value) =>
                Create(
                    MathF.Truncate(value.X),
                    MathF.Truncate(value.Y),
                    MathF.Truncate(value.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 DegreesToRadians(Vector3 value) =>
                Create(
                    value.X * (MathF.PI / 180.0f),
                    value.Y * (MathF.PI / 180.0f),
                    value.Z * (MathF.PI / 180.0f));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 RadiansToDegrees(Vector3 value) =>
                Create(
                    value.X * (180.0f / MathF.PI),
                    value.Y * (180.0f / MathF.PI),
                    value.Z * (180.0f / MathF.PI));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Negate(Vector3 value) =>
                Create(
                    -value.X,
                    -value.Y,
                    -value.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_UnaryNegation(Vector3 value) =>
                Create(
                    -value.X,
                    -value.Y,
                    -value.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Add(Vector3 left, Vector3 right) =>
                Create(
                    left.X + right.X,
                    left.Y + right.Y,
                    left.Z + right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_Addition(Vector3 left, Vector3 right) =>
                Create(
                    left.X + right.X,
                    left.Y + right.Y,
                    left.Z + right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Subtract(Vector3 left, Vector3 right) =>
                Create(
                    left.X - right.X,
                    left.Y - right.Y,
                    left.Z - right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_Subtraction(Vector3 left, Vector3 right) =>
                Create(
                    left.X - right.X,
                    left.Y - right.Y,
                    left.Z - right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Multiply(Vector3 left, Vector3 right) =>
                Create(
                    left.X * right.X,
                    left.Y * right.Y,
                    left.Z * right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_Multiply(Vector3 left, Vector3 right) =>
                Create(
                    left.X * right.X,
                    left.Y * right.Y,
                    left.Z * right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Divide(Vector3 left, Vector3 right) =>
                Create(
                    left.X / right.X,
                    left.Y / right.Y,
                    left.Z / right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_Division(Vector3 left, Vector3 right) =>
                Create(
                    left.X / right.X,
                    left.Y / right.Y,
                    left.Z / right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Min(Vector3 left, Vector3 right) =>
                Create(
                    MathF.Min(left.X, right.X),
                    MathF.Min(left.Y, right.Y),
                    MathF.Min(left.Z, right.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Max(Vector3 left, Vector3 right) =>
                Create(
                    MathF.Max(left.X, right.X),
                    MathF.Max(left.Y, right.Y),
                    MathF.Max(left.Z, right.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 MinNative(Vector3 left, Vector3 right) =>
                Create(
                    left.X < right.X ? left.X : right.X,
                    left.Y < right.Y ? left.Y : right.Y,
                    left.Z < right.Z ? left.Z : right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 MaxNative(Vector3 left, Vector3 right) =>
                Create(
                    left.X > right.X ? left.X : right.X,
                    left.Y > right.Y ? left.Y : right.Y,
                    left.Z > right.Z ? left.Z : right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 CopySign(Vector3 left, Vector3 right) =>
                Create(
                    MathF.CopySign(left.X, right.X),
                    MathF.CopySign(left.Y, right.Y),
                    MathF.CopySign(left.Z, right.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Multiply(Vector3 left, float right) =>
                Create(
                    left.X * right,
                    left.Y * right,
                    left.Z * right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_Multiply(Vector3 left, float right) =>
                Create(
                    left.X * right,
                    left.Y * right,
                    left.Z * right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Divide(Vector3 left, float right) =>
                Create(
                    left.X / right,
                    left.Y / right,
                    left.Z / right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_Division(Vector3 left, float right) =>
                Create(
                    left.X / right,
                    left.Y / right,
                    left.Z / right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Multiply(float left, Vector3 right) =>
                Create(
                    left * right.X,
                    left * right.Y,
                    left * right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 op_Multiply(float left, Vector3 right) =>
                Create(
                    left * right.X,
                    left * right.Y,
                    left * right.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Clamp(
                Vector3 first,
                Vector3 second,
                Vector3 third) =>
                Create(
                    MathF.Min(MathF.Max(first.X, second.X), third.X),
                    MathF.Min(MathF.Max(first.Y, second.Y), third.Y),
                    MathF.Min(MathF.Max(first.Z, second.Z), third.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 FusedMultiplyAdd(
                Vector3 first,
                Vector3 second,
                Vector3 third) =>
                Create(
                    MathF.FusedMultiplyAdd(first.X, second.X, third.X),
                    MathF.FusedMultiplyAdd(first.Y, second.Y, third.Y),
                    MathF.FusedMultiplyAdd(first.Z, second.Z, third.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 MultiplyAddEstimate(
                Vector3 first,
                Vector3 second,
                Vector3 third) =>
                Create(
                    float.MultiplyAddEstimate(first.X, second.X, third.X),
                    float.MultiplyAddEstimate(first.Y, second.Y, third.Y),
                    float.MultiplyAddEstimate(first.Z, second.Z, third.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Lerp(
                Vector3 first,
                Vector3 second,
                Vector3 third) =>
                Create(
                    first.X * (1.0f - third.X) + second.X * third.X,
                    first.Y * (1.0f - third.Y) + second.Y * third.Y,
                    first.Z * (1.0f - third.Z) + second.Z * third.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Lerp(Vector3 first, Vector3 second, float amount) =>
                Create(
                    first.X * (1.0f - amount) + second.X * amount,
                    first.Y * (1.0f - amount) + second.Y * amount,
                    first.Z * (1.0f - amount) + second.Z * amount);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static (Vector3 Sin, Vector3 Cos) SinCos(Vector3 value) =>
                (Sin(value), Cos(value));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Dot(Vector3 left, Vector3 right) =>
                left.X * right.X +
                left.Y * right.Y +
                left.Z * right.Z;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float LengthSquared(ref Vector3 self) => Dot(self, self);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Length(ref Vector3 self) => MathF.Sqrt(Dot(self, self));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float DistanceSquared(Vector3 left, Vector3 right)
            {
                var difference = op_Subtraction(left, right);
                return Dot(difference, difference);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Distance(Vector3 left, Vector3 right) =>
                MathF.Sqrt(DistanceSquared(left, right));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Normalize(Vector3 value) =>
                op_Division(value, MathF.Sqrt(Dot(value, value)));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Reflect(Vector3 vector, Vector3 normal) =>
                op_Subtraction(
                    vector,
                    op_Multiply(normal, 2.0f * Dot(vector, normal)));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Equality(Vector3 left, Vector3 right) =>
                left.X == right.X &
                left.Y == right.Y &
                left.Z == right.Z;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Inequality(Vector3 left, Vector3 right) =>
                !op_Equality(left, right);

            /// <summary>Unlike the operator it takes two NaN for equal.</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Equals(ref Vector3 self, Vector3 other) =>
                AreEqual(self.X, other.X) &
                AreEqual(self.Y, other.Y) &
                AreEqual(self.Z, other.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float get_Item(ref Vector3 self, int index) =>
                index == 0 ? self.X : index == 1 ? self.Y : self.Z;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void set_Item(ref Vector3 self, int index, float value)
            {
                self.X = index == 0 ? value : self.X;
                self.Y = index == 1 ? value : self.Y;
                self.Z = index == 2 ? value : self.Z;
            }
        }

        /// <summary>What kernels run for the members of <see cref="Vector4"/>.</summary>
        internal static partial class OfVector4
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Create(float x, float y, float z, float w)
            {
                Vector4 result = default;
                result.X = x;
                result.Y = y;
                result.Z = z;
                result.W = w;
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Create(float value) =>
                Create(value, value, value, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Vector4 self,
                float x,
                float y,
                float z,
                float w)
            {
                self.X = x;
                self.Y = y;
                self.Z = z;
                self.W = w;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(ref Vector4 self, float value) =>
                Construct(ref self, value, value, value, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_Zero() => Create(0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_One() => Create(1.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_E() => Create(MathF.E);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_Pi() => Create(MathF.PI);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_Tau() => Create(MathF.Tau);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_Epsilon() => Create(float.Epsilon);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_NaN() => Create(float.NaN);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_NegativeZero() => Create(-0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_NegativeInfinity() => Create(float.NegativeInfinity);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_PositiveInfinity() => Create(float.PositiveInfinity);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_UnitX() =>
                Create(1.0f, 0.0f, 0.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_UnitY() =>
                Create(0.0f, 1.0f, 0.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_UnitZ() =>
                Create(0.0f, 0.0f, 1.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 get_UnitW() =>
                Create(0.0f, 0.0f, 0.0f, 1.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Abs(Vector4 value) =>
                Create(
                    MathF.Abs(value.X),
                    MathF.Abs(value.Y),
                    MathF.Abs(value.Z),
                    MathF.Abs(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 SquareRoot(Vector4 value) =>
                Create(
                    MathF.Sqrt(value.X),
                    MathF.Sqrt(value.Y),
                    MathF.Sqrt(value.Z),
                    MathF.Sqrt(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Sin(Vector4 value) =>
                Create(
                    MathF.Sin(value.X),
                    MathF.Sin(value.Y),
                    MathF.Sin(value.Z),
                    MathF.Sin(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Cos(Vector4 value) =>
                Create(
                    MathF.Cos(value.X),
                    MathF.Cos(value.Y),
                    MathF.Cos(value.Z),
                    MathF.Cos(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Exp(Vector4 value) =>
                Create(
                    MathF.Exp(value.X),
                    MathF.Exp(value.Y),
                    MathF.Exp(value.Z),
                    MathF.Exp(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Log(Vector4 value) =>
                Create(
                    MathF.Log(value.X),
                    MathF.Log(value.Y),
                    MathF.Log(value.Z),
                    MathF.Log(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Log2(Vector4 value) =>
                Create(
                    MathF.Log2(value.X),
                    MathF.Log2(value.Y),
                    MathF.Log2(value.Z),
                    MathF.Log2(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Round(Vector4 value) =>
                Create(
                    MathF.Round(value.X),
                    MathF.Round(value.Y),
                    MathF.Round(value.Z),
                    MathF.Round(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Truncate(Vector4 value) =>
                Create(
                    MathF.Truncate(value.X),
                    MathF.Truncate(value.Y),
                    MathF.Truncate(value.Z),
                    MathF.Truncate(value.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 DegreesToRadians(Vector4 value) =>
                Create(
                    value.X * (MathF.PI / 180.0f),
                    value.Y * (MathF.PI / 180.0f),
                    value.Z * (MathF.PI / 180.0f),
                    value.W * (MathF.PI / 180.0f));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 RadiansToDegrees(Vector4 value) =>
                Create(
                    value.X * (180.0f / MathF.PI),
                    value.Y * (180.0f / MathF.PI),
                    value.Z * (180.0f / MathF.PI),
                    value.W * (180.0f / MathF.PI));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Negate(Vector4 value) =>
                Create(
                    -value.X,
                    -value.Y,
                    -value.Z,
                    -value.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_UnaryNegation(Vector4 value) =>
                Create(
                    -value.X,
                    -value.Y,
                    -value.Z,
                    -value.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Add(Vector4 left, Vector4 right) =>
                Create(
                    left.X + right.X,
                    left.Y + right.Y,
                    left.Z + right.Z,
                    left.W + right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_Addition(Vector4 left, Vector4 right) =>
                Create(
                    left.X + right.X,
                    left.Y + right.Y,
                    left.Z + right.Z,
                    left.W + right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Subtract(Vector4 left, Vector4 right) =>
                Create(
                    left.X - right.X,
                    left.Y - right.Y,
                    left.Z - right.Z,
                    left.W - right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_Subtraction(Vector4 left, Vector4 right) =>
                Create(
                    left.X - right.X,
                    left.Y - right.Y,
                    left.Z - right.Z,
                    left.W - right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Multiply(Vector4 left, Vector4 right) =>
                Create(
                    left.X * right.X,
                    left.Y * right.Y,
                    left.Z * right.Z,
                    left.W * right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_Multiply(Vector4 left, Vector4 right) =>
                Create(
                    left.X * right.X,
                    left.Y * right.Y,
                    left.Z * right.Z,
                    left.W * right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Divide(Vector4 left, Vector4 right) =>
                Create(
                    left.X / right.X,
                    left.Y / right.Y,
                    left.Z / right.Z,
                    left.W / right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_Division(Vector4 left, Vector4 right) =>
                Create(
                    left.X / right.X,
                    left.Y / right.Y,
                    left.Z / right.Z,
                    left.W / right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Min(Vector4 left, Vector4 right) =>
                Create(
                    MathF.Min(left.X, right.X),
                    MathF.Min(left.Y, right.Y),
                    MathF.Min(left.Z, right.Z),
                    MathF.Min(left.W, right.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Max(Vector4 left, Vector4 right) =>
                Create(
                    MathF.Max(left.X, right.X),
                    MathF.Max(left.Y, right.Y),
                    MathF.Max(left.Z, right.Z),
                    MathF.Max(left.W, right.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 MinNative(Vector4 left, Vector4 right) =>
                Create(
                    left.X < right.X ? left.X : right.X,
                    left.Y < right.Y ? left.Y : right.Y,
                    left.Z < right.Z ? left.Z : right.Z,
                    left.W < right.W ? left.W : right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 MaxNative(Vector4 left, Vector4 right) =>
                Create(
                    left.X > right.X ? left.X : right.X,
                    left.Y > right.Y ? left.Y : right.Y,
                    left.Z > right.Z ? left.Z : right.Z,
                    left.W > right.W ? left.W : right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 CopySign(Vector4 left, Vector4 right) =>
                Create(
                    MathF.CopySign(left.X, right.X),
                    MathF.CopySign(left.Y, right.Y),
                    MathF.CopySign(left.Z, right.Z),
                    MathF.CopySign(left.W, right.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Multiply(Vector4 left, float right) =>
                Create(
                    left.X * right,
                    left.Y * right,
                    left.Z * right,
                    left.W * right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_Multiply(Vector4 left, float right) =>
                Create(
                    left.X * right,
                    left.Y * right,
                    left.Z * right,
                    left.W * right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Divide(Vector4 left, float right) =>
                Create(
                    left.X / right,
                    left.Y / right,
                    left.Z / right,
                    left.W / right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_Division(Vector4 left, float right) =>
                Create(
                    left.X / right,
                    left.Y / right,
                    left.Z / right,
                    left.W / right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Multiply(float left, Vector4 right) =>
                Create(
                    left * right.X,
                    left * right.Y,
                    left * right.Z,
                    left * right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 op_Multiply(float left, Vector4 right) =>
                Create(
                    left * right.X,
                    left * right.Y,
                    left * right.Z,
                    left * right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Clamp(
                Vector4 first,
                Vector4 second,
                Vector4 third) =>
                Create(
                    MathF.Min(MathF.Max(first.X, second.X), third.X),
                    MathF.Min(MathF.Max(first.Y, second.Y), third.Y),
                    MathF.Min(MathF.Max(first.Z, second.Z), third.Z),
                    MathF.Min(MathF.Max(first.W, second.W), third.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 FusedMultiplyAdd(
                Vector4 first,
                Vector4 second,
                Vector4 third) =>
                Create(
                    MathF.FusedMultiplyAdd(first.X, second.X, third.X),
                    MathF.FusedMultiplyAdd(first.Y, second.Y, third.Y),
                    MathF.FusedMultiplyAdd(first.Z, second.Z, third.Z),
                    MathF.FusedMultiplyAdd(first.W, second.W, third.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 MultiplyAddEstimate(
                Vector4 first,
                Vector4 second,
                Vector4 third) =>
                Create(
                    float.MultiplyAddEstimate(first.X, second.X, third.X),
                    float.MultiplyAddEstimate(first.Y, second.Y, third.Y),
                    float.MultiplyAddEstimate(first.Z, second.Z, third.Z),
                    float.MultiplyAddEstimate(first.W, second.W, third.W));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Lerp(
                Vector4 first,
                Vector4 second,
                Vector4 third) =>
                Create(
                    first.X * (1.0f - third.X) + second.X * third.X,
                    first.Y * (1.0f - third.Y) + second.Y * third.Y,
                    first.Z * (1.0f - third.Z) + second.Z * third.Z,
                    first.W * (1.0f - third.W) + second.W * third.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Lerp(Vector4 first, Vector4 second, float amount) =>
                Create(
                    first.X * (1.0f - amount) + second.X * amount,
                    first.Y * (1.0f - amount) + second.Y * amount,
                    first.Z * (1.0f - amount) + second.Z * amount,
                    first.W * (1.0f - amount) + second.W * amount);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static (Vector4 Sin, Vector4 Cos) SinCos(Vector4 value) =>
                (Sin(value), Cos(value));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Dot(Vector4 left, Vector4 right) =>
                left.X * right.X +
                left.Y * right.Y +
                left.Z * right.Z +
                left.W * right.W;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float LengthSquared(ref Vector4 self) => Dot(self, self);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Length(ref Vector4 self) => MathF.Sqrt(Dot(self, self));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float DistanceSquared(Vector4 left, Vector4 right)
            {
                var difference = op_Subtraction(left, right);
                return Dot(difference, difference);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Distance(Vector4 left, Vector4 right) =>
                MathF.Sqrt(DistanceSquared(left, right));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Normalize(Vector4 value) =>
                op_Division(value, MathF.Sqrt(Dot(value, value)));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Equality(Vector4 left, Vector4 right) =>
                left.X == right.X &
                left.Y == right.Y &
                left.Z == right.Z &
                left.W == right.W;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Inequality(Vector4 left, Vector4 right) =>
                !op_Equality(left, right);

            /// <summary>Unlike the operator it takes two NaN for equal.</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Equals(ref Vector4 self, Vector4 other) =>
                AreEqual(self.X, other.X) &
                AreEqual(self.Y, other.Y) &
                AreEqual(self.Z, other.Z) &
                AreEqual(self.W, other.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float get_Item(ref Vector4 self, int index) =>
                index == 0 ? self.X : index == 1 ? self.Y : index == 2 ? self.Z : self.W;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void set_Item(ref Vector4 self, int index, float value)
            {
                self.X = index == 0 ? value : self.X;
                self.Y = index == 1 ? value : self.Y;
                self.Z = index == 2 ? value : self.Z;
                self.W = index == 3 ? value : self.W;
            }
        }

        /// <summary>What kernels run for the members of <see cref="Matrix3x2"/>.</summary>
        internal static partial class OfMatrix3x2
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Matrix3x2 self,
                float m11,
                float m12,
                float m21,
                float m22,
                float m31,
                float m32)
            {
                self.M11 = m11;
                self.M12 = m12;
                self.M21 = m21;
                self.M22 = m22;
                self.M31 = m31;
                self.M32 = m32;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Matrix3x2 get_Identity()
            {
                Matrix3x2 result = default;
                result.M11 = 1.0f;
                result.M22 = 1.0f;
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool get_IsIdentity(ref Matrix3x2 self) =>
                op_Equality(self, get_Identity());

            public static Matrix3x2 Negate(Matrix3x2 value)
            {
                Matrix3x2 result = default;
                result.M11 = -value.M11;
                result.M12 = -value.M12;
                result.M21 = -value.M21;
                result.M22 = -value.M22;
                result.M31 = -value.M31;
                result.M32 = -value.M32;
                return result;
            }

            public static Matrix3x2 op_UnaryNegation(Matrix3x2 value)
            {
                Matrix3x2 result = default;
                result.M11 = -value.M11;
                result.M12 = -value.M12;
                result.M21 = -value.M21;
                result.M22 = -value.M22;
                result.M31 = -value.M31;
                result.M32 = -value.M32;
                return result;
            }

            public static Matrix3x2 Add(Matrix3x2 left, Matrix3x2 right)
            {
                Matrix3x2 result = default;
                result.M11 = left.M11 + right.M11;
                result.M12 = left.M12 + right.M12;
                result.M21 = left.M21 + right.M21;
                result.M22 = left.M22 + right.M22;
                result.M31 = left.M31 + right.M31;
                result.M32 = left.M32 + right.M32;
                return result;
            }

            public static Matrix3x2 op_Addition(Matrix3x2 left, Matrix3x2 right)
            {
                Matrix3x2 result = default;
                result.M11 = left.M11 + right.M11;
                result.M12 = left.M12 + right.M12;
                result.M21 = left.M21 + right.M21;
                result.M22 = left.M22 + right.M22;
                result.M31 = left.M31 + right.M31;
                result.M32 = left.M32 + right.M32;
                return result;
            }

            public static Matrix3x2 Subtract(Matrix3x2 left, Matrix3x2 right)
            {
                Matrix3x2 result = default;
                result.M11 = left.M11 - right.M11;
                result.M12 = left.M12 - right.M12;
                result.M21 = left.M21 - right.M21;
                result.M22 = left.M22 - right.M22;
                result.M31 = left.M31 - right.M31;
                result.M32 = left.M32 - right.M32;
                return result;
            }

            public static Matrix3x2 op_Subtraction(Matrix3x2 left, Matrix3x2 right)
            {
                Matrix3x2 result = default;
                result.M11 = left.M11 - right.M11;
                result.M12 = left.M12 - right.M12;
                result.M21 = left.M21 - right.M21;
                result.M22 = left.M22 - right.M22;
                result.M31 = left.M31 - right.M31;
                result.M32 = left.M32 - right.M32;
                return result;
            }

            public static Matrix3x2 Multiply(Matrix3x2 left, float right)
            {
                Matrix3x2 result = default;
                result.M11 = left.M11 * right;
                result.M12 = left.M12 * right;
                result.M21 = left.M21 * right;
                result.M22 = left.M22 * right;
                result.M31 = left.M31 * right;
                result.M32 = left.M32 * right;
                return result;
            }

            public static Matrix3x2 op_Multiply(Matrix3x2 left, float right) =>
                Multiply(left, right);

            public static Matrix3x2 Multiply(Matrix3x2 left, Matrix3x2 right)
            {
                Matrix3x2 result = default;
                result.M11 =
                    left.M11 * right.M11 +
                    left.M12 * right.M21;
                result.M12 =
                    left.M11 * right.M12 +
                    left.M12 * right.M22;
                result.M21 =
                    left.M21 * right.M11 +
                    left.M22 * right.M21;
                result.M22 =
                    left.M21 * right.M12 +
                    left.M22 * right.M22;
                result.M31 =
                    left.M31 * right.M11 +
                    left.M32 * right.M21 +
                    right.M31;
                result.M32 =
                    left.M31 * right.M12 +
                    left.M32 * right.M22 +
                    right.M32;
                return result;
            }

            public static Matrix3x2 op_Multiply(Matrix3x2 left, Matrix3x2 right) =>
                Multiply(left, right);

            public static Matrix3x2 Lerp(Matrix3x2 first, Matrix3x2 second, float amount)
            {
                Matrix3x2 result = default;
                result.M11 =
                    first.M11 * (1.0f - amount) + second.M11 * amount;
                result.M12 =
                    first.M12 * (1.0f - amount) + second.M12 * amount;
                result.M21 =
                    first.M21 * (1.0f - amount) + second.M21 * amount;
                result.M22 =
                    first.M22 * (1.0f - amount) + second.M22 * amount;
                result.M31 =
                    first.M31 * (1.0f - amount) + second.M31 * amount;
                result.M32 =
                    first.M32 * (1.0f - amount) + second.M32 * amount;
                return result;
            }

            public static bool op_Equality(Matrix3x2 left, Matrix3x2 right) =>
                left.M11 == right.M11 &
                left.M12 == right.M12 &
                left.M21 == right.M21 &
                left.M22 == right.M22 &
                left.M31 == right.M31 &
                left.M32 == right.M32;

            public static bool op_Inequality(Matrix3x2 left, Matrix3x2 right) =>
                !op_Equality(left, right);
        }

        /// <summary>What kernels run for the members of <see cref="Matrix4x4"/>.</summary>
        internal static partial class OfMatrix4x4
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Matrix4x4 self,
                float m11,
                float m12,
                float m13,
                float m14,
                float m21,
                float m22,
                float m23,
                float m24,
                float m31,
                float m32,
                float m33,
                float m34,
                float m41,
                float m42,
                float m43,
                float m44)
            {
                self.M11 = m11;
                self.M12 = m12;
                self.M13 = m13;
                self.M14 = m14;
                self.M21 = m21;
                self.M22 = m22;
                self.M23 = m23;
                self.M24 = m24;
                self.M31 = m31;
                self.M32 = m32;
                self.M33 = m33;
                self.M34 = m34;
                self.M41 = m41;
                self.M42 = m42;
                self.M43 = m43;
                self.M44 = m44;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Matrix4x4 get_Identity()
            {
                Matrix4x4 result = default;
                result.M11 = 1.0f;
                result.M22 = 1.0f;
                result.M33 = 1.0f;
                result.M44 = 1.0f;
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool get_IsIdentity(ref Matrix4x4 self) =>
                op_Equality(self, get_Identity());

            public static Matrix4x4 Negate(Matrix4x4 value)
            {
                Matrix4x4 result = default;
                result.M11 = -value.M11;
                result.M12 = -value.M12;
                result.M13 = -value.M13;
                result.M14 = -value.M14;
                result.M21 = -value.M21;
                result.M22 = -value.M22;
                result.M23 = -value.M23;
                result.M24 = -value.M24;
                result.M31 = -value.M31;
                result.M32 = -value.M32;
                result.M33 = -value.M33;
                result.M34 = -value.M34;
                result.M41 = -value.M41;
                result.M42 = -value.M42;
                result.M43 = -value.M43;
                result.M44 = -value.M44;
                return result;
            }

            public static Matrix4x4 op_UnaryNegation(Matrix4x4 value)
            {
                Matrix4x4 result = default;
                result.M11 = -value.M11;
                result.M12 = -value.M12;
                result.M13 = -value.M13;
                result.M14 = -value.M14;
                result.M21 = -value.M21;
                result.M22 = -value.M22;
                result.M23 = -value.M23;
                result.M24 = -value.M24;
                result.M31 = -value.M31;
                result.M32 = -value.M32;
                result.M33 = -value.M33;
                result.M34 = -value.M34;
                result.M41 = -value.M41;
                result.M42 = -value.M42;
                result.M43 = -value.M43;
                result.M44 = -value.M44;
                return result;
            }

            public static Matrix4x4 Add(Matrix4x4 left, Matrix4x4 right)
            {
                Matrix4x4 result = default;
                result.M11 = left.M11 + right.M11;
                result.M12 = left.M12 + right.M12;
                result.M13 = left.M13 + right.M13;
                result.M14 = left.M14 + right.M14;
                result.M21 = left.M21 + right.M21;
                result.M22 = left.M22 + right.M22;
                result.M23 = left.M23 + right.M23;
                result.M24 = left.M24 + right.M24;
                result.M31 = left.M31 + right.M31;
                result.M32 = left.M32 + right.M32;
                result.M33 = left.M33 + right.M33;
                result.M34 = left.M34 + right.M34;
                result.M41 = left.M41 + right.M41;
                result.M42 = left.M42 + right.M42;
                result.M43 = left.M43 + right.M43;
                result.M44 = left.M44 + right.M44;
                return result;
            }

            public static Matrix4x4 op_Addition(Matrix4x4 left, Matrix4x4 right)
            {
                Matrix4x4 result = default;
                result.M11 = left.M11 + right.M11;
                result.M12 = left.M12 + right.M12;
                result.M13 = left.M13 + right.M13;
                result.M14 = left.M14 + right.M14;
                result.M21 = left.M21 + right.M21;
                result.M22 = left.M22 + right.M22;
                result.M23 = left.M23 + right.M23;
                result.M24 = left.M24 + right.M24;
                result.M31 = left.M31 + right.M31;
                result.M32 = left.M32 + right.M32;
                result.M33 = left.M33 + right.M33;
                result.M34 = left.M34 + right.M34;
                result.M41 = left.M41 + right.M41;
                result.M42 = left.M42 + right.M42;
                result.M43 = left.M43 + right.M43;
                result.M44 = left.M44 + right.M44;
                return result;
            }

            public static Matrix4x4 Subtract(Matrix4x4 left, Matrix4x4 right)
            {
                Matrix4x4 result = default;
                result.M11 = left.M11 - right.M11;
                result.M12 = left.M12 - right.M12;
                result.M13 = left.M13 - right.M13;
                result.M14 = left.M14 - right.M14;
                result.M21 = left.M21 - right.M21;
                result.M22 = left.M22 - right.M22;
                result.M23 = left.M23 - right.M23;
                result.M24 = left.M24 - right.M24;
                result.M31 = left.M31 - right.M31;
                result.M32 = left.M32 - right.M32;
                result.M33 = left.M33 - right.M33;
                result.M34 = left.M34 - right.M34;
                result.M41 = left.M41 - right.M41;
                result.M42 = left.M42 - right.M42;
                result.M43 = left.M43 - right.M43;
                result.M44 = left.M44 - right.M44;
                return result;
            }

            public static Matrix4x4 op_Subtraction(Matrix4x4 left, Matrix4x4 right)
            {
                Matrix4x4 result = default;
                result.M11 = left.M11 - right.M11;
                result.M12 = left.M12 - right.M12;
                result.M13 = left.M13 - right.M13;
                result.M14 = left.M14 - right.M14;
                result.M21 = left.M21 - right.M21;
                result.M22 = left.M22 - right.M22;
                result.M23 = left.M23 - right.M23;
                result.M24 = left.M24 - right.M24;
                result.M31 = left.M31 - right.M31;
                result.M32 = left.M32 - right.M32;
                result.M33 = left.M33 - right.M33;
                result.M34 = left.M34 - right.M34;
                result.M41 = left.M41 - right.M41;
                result.M42 = left.M42 - right.M42;
                result.M43 = left.M43 - right.M43;
                result.M44 = left.M44 - right.M44;
                return result;
            }

            public static Matrix4x4 Multiply(Matrix4x4 left, float right)
            {
                Matrix4x4 result = default;
                result.M11 = left.M11 * right;
                result.M12 = left.M12 * right;
                result.M13 = left.M13 * right;
                result.M14 = left.M14 * right;
                result.M21 = left.M21 * right;
                result.M22 = left.M22 * right;
                result.M23 = left.M23 * right;
                result.M24 = left.M24 * right;
                result.M31 = left.M31 * right;
                result.M32 = left.M32 * right;
                result.M33 = left.M33 * right;
                result.M34 = left.M34 * right;
                result.M41 = left.M41 * right;
                result.M42 = left.M42 * right;
                result.M43 = left.M43 * right;
                result.M44 = left.M44 * right;
                return result;
            }

            public static Matrix4x4 op_Multiply(Matrix4x4 left, float right) =>
                Multiply(left, right);

            public static Matrix4x4 Multiply(Matrix4x4 left, Matrix4x4 right)
            {
                Matrix4x4 result = default;
                result.M11 =
                    left.M11 * right.M11 +
                    left.M12 * right.M21 +
                    left.M13 * right.M31 +
                    left.M14 * right.M41;
                result.M12 =
                    left.M11 * right.M12 +
                    left.M12 * right.M22 +
                    left.M13 * right.M32 +
                    left.M14 * right.M42;
                result.M13 =
                    left.M11 * right.M13 +
                    left.M12 * right.M23 +
                    left.M13 * right.M33 +
                    left.M14 * right.M43;
                result.M14 =
                    left.M11 * right.M14 +
                    left.M12 * right.M24 +
                    left.M13 * right.M34 +
                    left.M14 * right.M44;
                result.M21 =
                    left.M21 * right.M11 +
                    left.M22 * right.M21 +
                    left.M23 * right.M31 +
                    left.M24 * right.M41;
                result.M22 =
                    left.M21 * right.M12 +
                    left.M22 * right.M22 +
                    left.M23 * right.M32 +
                    left.M24 * right.M42;
                result.M23 =
                    left.M21 * right.M13 +
                    left.M22 * right.M23 +
                    left.M23 * right.M33 +
                    left.M24 * right.M43;
                result.M24 =
                    left.M21 * right.M14 +
                    left.M22 * right.M24 +
                    left.M23 * right.M34 +
                    left.M24 * right.M44;
                result.M31 =
                    left.M31 * right.M11 +
                    left.M32 * right.M21 +
                    left.M33 * right.M31 +
                    left.M34 * right.M41;
                result.M32 =
                    left.M31 * right.M12 +
                    left.M32 * right.M22 +
                    left.M33 * right.M32 +
                    left.M34 * right.M42;
                result.M33 =
                    left.M31 * right.M13 +
                    left.M32 * right.M23 +
                    left.M33 * right.M33 +
                    left.M34 * right.M43;
                result.M34 =
                    left.M31 * right.M14 +
                    left.M32 * right.M24 +
                    left.M33 * right.M34 +
                    left.M34 * right.M44;
                result.M41 =
                    left.M41 * right.M11 +
                    left.M42 * right.M21 +
                    left.M43 * right.M31 +
                    left.M44 * right.M41;
                result.M42 =
                    left.M41 * right.M12 +
                    left.M42 * right.M22 +
                    left.M43 * right.M32 +
                    left.M44 * right.M42;
                result.M43 =
                    left.M41 * right.M13 +
                    left.M42 * right.M23 +
                    left.M43 * right.M33 +
                    left.M44 * right.M43;
                result.M44 =
                    left.M41 * right.M14 +
                    left.M42 * right.M24 +
                    left.M43 * right.M34 +
                    left.M44 * right.M44;
                return result;
            }

            public static Matrix4x4 op_Multiply(Matrix4x4 left, Matrix4x4 right) =>
                Multiply(left, right);

            public static Matrix4x4 Lerp(Matrix4x4 first, Matrix4x4 second, float amount)
            {
                Matrix4x4 result = default;
                result.M11 =
                    first.M11 * (1.0f - amount) + second.M11 * amount;
                result.M12 =
                    first.M12 * (1.0f - amount) + second.M12 * amount;
                result.M13 =
                    first.M13 * (1.0f - amount) + second.M13 * amount;
                result.M14 =
                    first.M14 * (1.0f - amount) + second.M14 * amount;
                result.M21 =
                    first.M21 * (1.0f - amount) + second.M21 * amount;
                result.M22 =
                    first.M22 * (1.0f - amount) + second.M22 * amount;
                result.M23 =
                    first.M23 * (1.0f - amount) + second.M23 * amount;
                result.M24 =
                    first.M24 * (1.0f - amount) + second.M24 * amount;
                result.M31 =
                    first.M31 * (1.0f - amount) + second.M31 * amount;
                result.M32 =
                    first.M32 * (1.0f - amount) + second.M32 * amount;
                result.M33 =
                    first.M33 * (1.0f - amount) + second.M33 * amount;
                result.M34 =
                    first.M34 * (1.0f - amount) + second.M34 * amount;
                result.M41 =
                    first.M41 * (1.0f - amount) + second.M41 * amount;
                result.M42 =
                    first.M42 * (1.0f - amount) + second.M42 * amount;
                result.M43 =
                    first.M43 * (1.0f - amount) + second.M43 * amount;
                result.M44 =
                    first.M44 * (1.0f - amount) + second.M44 * amount;
                return result;
            }

            public static bool op_Equality(Matrix4x4 left, Matrix4x4 right) =>
                left.M11 == right.M11 &
                left.M12 == right.M12 &
                left.M13 == right.M13 &
                left.M14 == right.M14 &
                left.M21 == right.M21 &
                left.M22 == right.M22 &
                left.M23 == right.M23 &
                left.M24 == right.M24 &
                left.M31 == right.M31 &
                left.M32 == right.M32 &
                left.M33 == right.M33 &
                left.M34 == right.M34 &
                left.M41 == right.M41 &
                left.M42 == right.M42 &
                left.M43 == right.M43 &
                left.M44 == right.M44;

            public static bool op_Inequality(Matrix4x4 left, Matrix4x4 right) =>
                !op_Equality(left, right);
        }

    }
}
