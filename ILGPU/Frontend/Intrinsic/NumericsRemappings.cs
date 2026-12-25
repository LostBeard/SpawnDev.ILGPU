// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: NumericsRemappings.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;

namespace ILGPU.Frontend.Intrinsic
{
    /// <summary>
    /// The vectors, quaternions, planes and matrices of <see cref="System.Numerics"/> in
    /// kernels.
    /// </summary>
    /// <remarks>
    /// .NET computes them with the vector instructions of the processor, which no GPU
    /// compiler can follow: not even <c>new Vector3(x, y, z)</c> compiled. Kernels run the
    /// functions of the nested classes instead, which work on the components. They are
    /// found by the name and the parameters of the member a kernel uses; an instance is
    /// passed by reference, and a constructor is called <c>Construct</c>. A member without
    /// a function here is compiled from the code of .NET, as before.
    /// </remarks>
    static partial class NumericsRemappings
    {
        /// <summary>
        /// Replaces a member of <see cref="System.Numerics"/> by the function for kernels.
        /// </summary>
        /// <param name="context">The invocation context.</param>
        public static void Remap(ref InvocationContext context)
        {
            var method = context.Method;
            var type = method.DeclaringType;
            if (type is null || GetFunctions(type) is not { } functions)
                return;

            var parameters = method.GetParameters();
            int offset = method.IsStatic ? 0 : 1;
            var types = new Type[parameters.Length + offset];
            if (offset > 0)
                types[0] = type.MakeByRefType();
            for (int i = 0; i < parameters.Length; ++i)
                types[i + offset] = parameters[i].ParameterType;
            var function = functions.GetMethod(
                method.IsConstructor ? "Construct" : method.Name,
                BindingFlags.Public | BindingFlags.Static,
                null,
                types,
                null);
            if (function is not null)
                context.Method = function;
        }

        [return: DynamicallyAccessedMembers(TrimmingAnnotations.PublicMethods)]
        private static Type? GetFunctions(Type type)
        {
            if (type == typeof(Vector2))
                return typeof(OfVector2);
            if (type == typeof(Vector3))
                return typeof(OfVector3);
            if (type == typeof(Vector4))
                return typeof(OfVector4);
            if (type == typeof(Quaternion))
                return typeof(OfQuaternion);
            if (type == typeof(Plane))
                return typeof(OfPlane);
            if (type == typeof(Matrix3x2))
                return typeof(OfMatrix3x2);
            if (type == typeof(Vector))
                return typeof(OfVector);
            return type == typeof(Matrix4x4) ? typeof(OfMatrix4x4) : null;
        }

        /// <summary>True if two numbers are equal or both are NaN.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool AreEqual(float left, float right) =>
            left == right | float.IsNaN(left) & float.IsNaN(right);

        #region Vectors

        partial class OfVector2
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Transform(Vector2 position, Matrix3x2 matrix) =>
                Create(
                    position.X * matrix.M11 + position.Y * matrix.M21 + matrix.M31,
                    position.X * matrix.M12 + position.Y * matrix.M22 + matrix.M32);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Transform(Vector2 position, Matrix4x4 matrix) =>
                Create(
                    position.X * matrix.M11 + position.Y * matrix.M21 + matrix.M41,
                    position.X * matrix.M12 + position.Y * matrix.M22 + matrix.M42);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 Transform(Vector2 value, Quaternion rotation)
            {
                var result = OfQuaternion.Rotate(value.X, value.Y, 0.0f, rotation);
                return Create(result.X, result.Y);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 TransformNormal(Vector2 normal, Matrix3x2 matrix) =>
                Create(
                    normal.X * matrix.M11 + normal.Y * matrix.M21,
                    normal.X * matrix.M12 + normal.Y * matrix.M22);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 TransformNormal(Vector2 normal, Matrix4x4 matrix) =>
                Create(
                    normal.X * matrix.M11 + normal.Y * matrix.M21,
                    normal.X * matrix.M12 + normal.Y * matrix.M22);
        }

        partial class OfVector3
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Create(Vector2 vector, float z) =>
                Create(vector.X, vector.Y, z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(ref Vector3 self, Vector2 value, float z) =>
                Construct(ref self, value.X, value.Y, z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Cross(Vector3 left, Vector3 right) =>
                Create(
                    left.Y * right.Z - left.Z * right.Y,
                    left.Z * right.X - left.X * right.Z,
                    left.X * right.Y - left.Y * right.X);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Transform(Vector3 position, Matrix4x4 matrix) =>
                Create(
                    position.X * matrix.M11 + position.Y * matrix.M21 +
                    position.Z * matrix.M31 + matrix.M41,
                    position.X * matrix.M12 + position.Y * matrix.M22 +
                    position.Z * matrix.M32 + matrix.M42,
                    position.X * matrix.M13 + position.Y * matrix.M23 +
                    position.Z * matrix.M33 + matrix.M43);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 Transform(Vector3 value, Quaternion rotation) =>
                OfQuaternion.Rotate(value.X, value.Y, value.Z, rotation);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 TransformNormal(Vector3 normal, Matrix4x4 matrix) =>
                Create(
                    normal.X * matrix.M11 + normal.Y * matrix.M21 +
                    normal.Z * matrix.M31,
                    normal.X * matrix.M12 + normal.Y * matrix.M22 +
                    normal.Z * matrix.M32,
                    normal.X * matrix.M13 + normal.Y * matrix.M23 +
                    normal.Z * matrix.M33);
        }

        partial class OfVector4
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Create(Vector2 vector, float z, float w) =>
                Create(vector.X, vector.Y, z, w);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Create(Vector3 vector, float w) =>
                Create(vector.X, vector.Y, vector.Z, w);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Vector4 self,
                Vector2 value,
                float z,
                float w) =>
                Construct(ref self, value.X, value.Y, z, w);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(ref Vector4 self, Vector3 value, float w) =>
                Construct(ref self, value.X, value.Y, value.Z, w);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Transform(Vector2 position, Matrix4x4 matrix) =>
                Transform(Create(position, 0.0f, 1.0f), matrix);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Transform(Vector3 position, Matrix4x4 matrix) =>
                Transform(Create(position, 1.0f), matrix);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Transform(Vector4 vector, Matrix4x4 matrix) =>
                Create(
                    vector.X * matrix.M11 + vector.Y * matrix.M21 +
                    vector.Z * matrix.M31 + vector.W * matrix.M41,
                    vector.X * matrix.M12 + vector.Y * matrix.M22 +
                    vector.Z * matrix.M32 + vector.W * matrix.M42,
                    vector.X * matrix.M13 + vector.Y * matrix.M23 +
                    vector.Z * matrix.M33 + vector.W * matrix.M43,
                    vector.X * matrix.M14 + vector.Y * matrix.M24 +
                    vector.Z * matrix.M34 + vector.W * matrix.M44);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Transform(Vector2 value, Quaternion rotation) =>
                Transform(Create(value, 0.0f, 1.0f), rotation);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Transform(Vector3 value, Quaternion rotation) =>
                Transform(Create(value, 1.0f), rotation);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 Transform(Vector4 value, Quaternion rotation) =>
                Create(
                    OfQuaternion.Rotate(value.X, value.Y, value.Z, rotation),
                    value.W * OfQuaternion.Dot(rotation, rotation));
        }

        /// <summary>
        /// What kernels run for the conversions of <see cref="Vector"/>: a component that is
        /// not there becomes zero.
        /// </summary>
        internal static class OfVector
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 AsVector2(Vector3 value) =>
                OfVector2.Create(value.X, value.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 AsVector2(Vector4 value) =>
                OfVector2.Create(value.X, value.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 AsVector3(Vector2 value) =>
                OfVector3.Create(value.X, value.Y, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 AsVector3(Vector4 value) =>
                OfVector3.Create(value.X, value.Y, value.Z);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 AsVector4(Vector2 value) =>
                OfVector4.Create(value.X, value.Y, 0.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 AsVector4(Vector3 value) =>
                OfVector4.Create(value.X, value.Y, value.Z, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 AsVector4(Quaternion value) =>
                OfVector4.Create(value.X, value.Y, value.Z, value.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 AsVector4(Plane value) =>
                OfVector4.Create(value.Normal, value.D);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float GetElement(Vector2 vector, int index) =>
                OfVector2.get_Item(ref vector, index);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 WithElement(Vector2 vector, int index, float value)
            {
                OfVector2.set_Item(ref vector, index, value);
                return vector;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float ToScalar(Vector2 vector) => vector.X;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float GetElement(Vector3 vector, int index) =>
                OfVector3.get_Item(ref vector, index);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 WithElement(Vector3 vector, int index, float value)
            {
                OfVector3.set_Item(ref vector, index, value);
                return vector;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float ToScalar(Vector3 vector) => vector.X;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float GetElement(Vector4 vector, int index) =>
                OfVector4.get_Item(ref vector, index);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 WithElement(Vector4 vector, int index, float value)
            {
                OfVector4.set_Item(ref vector, index, value);
                return vector;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float ToScalar(Vector4 vector) => vector.X;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 AsVector3Unsafe(Vector2 value) =>
                AsVector3(value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 AsVector4Unsafe(Vector2 value) =>
                AsVector4(value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector4 AsVector4Unsafe(Vector3 value) =>
                AsVector4(value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion AsQuaternion(Vector4 value)
            {
                Quaternion result = default;
                OfQuaternion.Construct(ref result, value.X, value.Y, value.Z, value.W);
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Plane AsPlane(Vector4 value)
            {
                Plane result = default;
                OfPlane.Construct(ref result, value);
                return result;
            }
        }

        #endregion

        #region Quaternion

        /// <summary>What kernels run for the members of <see cref="Quaternion"/>.</summary>
        internal static class OfQuaternion
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Quaternion Create(float x, float y, float z, float w)
            {
                Quaternion result = default;
                result.X = x;
                result.Y = y;
                result.Z = z;
                result.W = w;
                return result;
            }

            /// <summary>
            /// q * v * conjugate(q), as .NET has it: a quaternion that is not normalized
            /// also scales by the square of its length.
            /// </summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal static Vector3 Rotate(float x, float y, float z, Quaternion q)
            {
                float along = 2.0f * (q.X * x + q.Y * y + q.Z * z);
                float scale = q.W * q.W - (q.X * q.X + q.Y * q.Y + q.Z * q.Z);
                float around = 2.0f * q.W;
                return OfVector3.Create(
                    scale * x + along * q.X + around * (q.Y * z - q.Z * y),
                    scale * y + along * q.Y + around * (q.Z * x - q.X * z),
                    scale * z + along * q.Z + around * (q.X * y - q.Y * x));
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Quaternion self,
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
            public static void Construct(
                ref Quaternion self,
                Vector3 vectorPart,
                float scalarPart) =>
                Construct(ref self, vectorPart.X, vectorPart.Y, vectorPart.Z, scalarPart);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion get_Zero() => default;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion get_Identity() => Create(0.0f, 0.0f, 0.0f, 1.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool get_IsIdentity(ref Quaternion self) =>
                op_Equality(self, get_Identity());

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float get_Item(ref Quaternion self, int index) =>
                index == 0
                ? self.X
                : index == 1 ? self.Y : index == 2 ? self.Z : self.W;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void set_Item(ref Quaternion self, int index, float value)
            {
                self.X = index == 0 ? value : self.X;
                self.Y = index == 1 ? value : self.Y;
                self.Z = index == 2 ? value : self.Z;
                self.W = index == 3 ? value : self.W;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Add(Quaternion left, Quaternion right) =>
                Create(
                    left.X + right.X,
                    left.Y + right.Y,
                    left.Z + right.Z,
                    left.W + right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion op_Addition(Quaternion left, Quaternion right) =>
                Add(left, right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Subtract(Quaternion left, Quaternion right) =>
                Create(
                    left.X - right.X,
                    left.Y - right.Y,
                    left.Z - right.Z,
                    left.W - right.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion op_Subtraction(Quaternion left, Quaternion right) =>
                Subtract(left, right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Negate(Quaternion value) =>
                Create(-value.X, -value.Y, -value.Z, -value.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion op_UnaryNegation(Quaternion value) => Negate(value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Multiply(Quaternion left, float right) =>
                Create(
                    left.X * right,
                    left.Y * right,
                    left.Z * right,
                    left.W * right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion op_Multiply(Quaternion left, float right) =>
                Multiply(left, right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Multiply(Quaternion left, Quaternion right) =>
                Create(
                    left.X * right.W + right.X * left.W +
                    left.Y * right.Z - left.Z * right.Y,
                    left.Y * right.W + right.Y * left.W +
                    left.Z * right.X - left.X * right.Z,
                    left.Z * right.W + right.Z * left.W +
                    left.X * right.Y - left.Y * right.X,
                    left.W * right.W -
                    (left.X * right.X + left.Y * right.Y + left.Z * right.Z));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion op_Multiply(Quaternion left, Quaternion right) =>
                Multiply(left, right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Concatenate(Quaternion first, Quaternion second) =>
                Multiply(second, first);

            /// <summary>The inverse is zero for very short quaternions.</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Inverse(Quaternion value)
            {
                float length = Dot(value, value);
                return length <= 1.192092896e-7f
                    ? default
                    : Create(
                        -value.X / length,
                        -value.Y / length,
                        -value.Z / length,
                        value.W / length);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Divide(Quaternion left, Quaternion right) =>
                Multiply(left, Inverse(right));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion op_Division(Quaternion left, Quaternion right) =>
                Divide(left, right);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Conjugate(Quaternion value) =>
                Create(-value.X, -value.Y, -value.Z, value.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Dot(Quaternion left, Quaternion right) =>
                left.X * right.X +
                left.Y * right.Y +
                left.Z * right.Z +
                left.W * right.W;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float LengthSquared(ref Quaternion self) => Dot(self, self);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Length(ref Quaternion self) => MathF.Sqrt(Dot(self, self));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Quaternion Normalize(Quaternion value)
            {
                float length = MathF.Sqrt(Dot(value, value));
                return Create(
                    value.X / length,
                    value.Y / length,
                    value.Z / length,
                    value.W / length);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Quaternion Mix(
                Quaternion first,
                float firstFactor,
                Quaternion second,
                float secondFactor) =>
                Create(
                    first.X * firstFactor + second.X * secondFactor,
                    first.Y * firstFactor + second.Y * secondFactor,
                    first.Z * firstFactor + second.Z * secondFactor,
                    first.W * firstFactor + second.W * secondFactor);

            /// <summary>The shorter way round, normalized.</summary>
            public static Quaternion Lerp(
                Quaternion first,
                Quaternion second,
                float amount) =>
                Normalize(Mix(
                    first,
                    1.0f - amount,
                    second,
                    Dot(first, second) >= 0.0f ? amount : -amount));

            public static Quaternion Slerp(
                Quaternion first,
                Quaternion second,
                float amount)
            {
                float cosine = Dot(first, second);
                float sign = cosine < 0.0f ? -1.0f : 1.0f;
                cosine *= sign;
                float firstFactor = 1.0f - amount;
                float secondFactor = amount;
                // Two that are nearly the same lie on a line
                if (!(cosine > 1.0f - 1e-6f))
                {
                    float angle = MathF.Acos(cosine);
                    float scale = 1.0f / MathF.Sin(angle);
                    firstFactor = MathF.Sin((1.0f - amount) * angle) * scale;
                    secondFactor = MathF.Sin(amount * angle) * scale;
                }
                return Mix(first, firstFactor, second, secondFactor * sign);
            }

            public static Quaternion CreateFromAxisAngle(Vector3 axis, float angle)
            {
                float sine = MathF.Sin(angle * 0.5f);
                return Create(
                    axis.X * sine,
                    axis.Y * sine,
                    axis.Z * sine,
                    MathF.Cos(angle * 0.5f));
            }

            public static Quaternion CreateFromYawPitchRoll(
                float yaw,
                float pitch,
                float roll)
            {
                float sr = MathF.Sin(roll * 0.5f);
                float cr = MathF.Cos(roll * 0.5f);
                float sp = MathF.Sin(pitch * 0.5f);
                float cp = MathF.Cos(pitch * 0.5f);
                float sy = MathF.Sin(yaw * 0.5f);
                float cy = MathF.Cos(yaw * 0.5f);
                return Create(
                    cy * sp * cr + sy * cp * sr,
                    sy * cp * cr - cy * sp * sr,
                    cy * cp * sr - sy * sp * cr,
                    cy * cp * cr + sy * sp * sr);
            }

            public static Quaternion CreateFromRotationMatrix(Matrix4x4 matrix)
            {
                float trace = matrix.M11 + matrix.M22 + matrix.M33;
                if (trace > 0.0f)
                {
                    float s = MathF.Sqrt(trace + 1.0f);
                    float inverse = 0.5f / s;
                    return Create(
                        (matrix.M23 - matrix.M32) * inverse,
                        (matrix.M31 - matrix.M13) * inverse,
                        (matrix.M12 - matrix.M21) * inverse,
                        s * 0.5f);
                }
                if (matrix.M11 >= matrix.M22 && matrix.M11 >= matrix.M33)
                {
                    float s = MathF.Sqrt(1.0f + matrix.M11 - matrix.M22 - matrix.M33);
                    float inverse = 0.5f / s;
                    return Create(
                        s * 0.5f,
                        (matrix.M12 + matrix.M21) * inverse,
                        (matrix.M13 + matrix.M31) * inverse,
                        (matrix.M23 - matrix.M32) * inverse);
                }
                if (matrix.M22 > matrix.M33)
                {
                    float s = MathF.Sqrt(1.0f + matrix.M22 - matrix.M11 - matrix.M33);
                    float inverse = 0.5f / s;
                    return Create(
                        (matrix.M21 + matrix.M12) * inverse,
                        s * 0.5f,
                        (matrix.M32 + matrix.M23) * inverse,
                        (matrix.M31 - matrix.M13) * inverse);
                }
                else
                {
                    float s = MathF.Sqrt(1.0f + matrix.M33 - matrix.M11 - matrix.M22);
                    float inverse = 0.5f / s;
                    return Create(
                        (matrix.M31 + matrix.M13) * inverse,
                        (matrix.M32 + matrix.M23) * inverse,
                        s * 0.5f,
                        (matrix.M12 - matrix.M21) * inverse);
                }
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Equality(Quaternion left, Quaternion right) =>
                left.X == right.X &
                left.Y == right.Y &
                left.Z == right.Z &
                left.W == right.W;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Inequality(Quaternion left, Quaternion right) =>
                !op_Equality(left, right);

            /// <summary>Unlike the operator it takes two NaN for equal.</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool Equals(ref Quaternion self, Quaternion other) =>
                AreEqual(self.X, other.X) &
                AreEqual(self.Y, other.Y) &
                AreEqual(self.Z, other.Z) &
                AreEqual(self.W, other.W);
        }

        #endregion

        #region Plane

        /// <summary>What kernels run for the members of <see cref="Plane"/>.</summary>
        internal static class OfPlane
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Plane Create(Vector3 normal, float d)
            {
                Plane result = default;
                result.Normal = normal;
                result.D = d;
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(
                ref Plane self,
                float x,
                float y,
                float z,
                float d) =>
                Construct(ref self, OfVector3.Create(x, y, z), d);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(ref Plane self, Vector3 normal, float d)
            {
                self.Normal = normal;
                self.D = d;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void Construct(ref Plane self, Vector4 value) =>
                Construct(ref self, OfVector3.Create(value.X, value.Y, value.Z), value.W);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float Dot(Plane plane, Vector4 value) =>
                plane.Normal.X * value.X +
                plane.Normal.Y * value.Y +
                plane.Normal.Z * value.Z +
                plane.D * value.W;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float DotCoordinate(Plane plane, Vector3 value) =>
                OfVector3.Dot(plane.Normal, value) + plane.D;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float DotNormal(Plane plane, Vector3 value) =>
                OfVector3.Dot(plane.Normal, value);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Plane Normalize(Plane value)
            {
                float length = MathF.Sqrt(OfVector3.Dot(value.Normal, value.Normal));
                return Create(
                    OfVector3.op_Division(value.Normal, length),
                    value.D / length);
            }

            public static Plane CreateFromVertices(
                Vector3 first,
                Vector3 second,
                Vector3 third)
            {
                var normal = OfVector3.Normalize(OfVector3.Cross(
                    OfVector3.op_Subtraction(second, first),
                    OfVector3.op_Subtraction(third, first)));
                return Create(normal, -OfVector3.Dot(normal, first));
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Plane Transform(Plane plane, Quaternion rotation) =>
                Create(
                    OfVector3.Transform(plane.Normal, rotation),
                    plane.D * OfQuaternion.Dot(rotation, rotation));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Equality(Plane left, Plane right) =>
                OfVector3.op_Equality(left.Normal, right.Normal) & left.D == right.D;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static bool op_Inequality(Plane left, Plane right) =>
                !op_Equality(left, right);
        }

        #endregion

        #region Matrices

        partial class OfMatrix3x2
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Matrix3x2 Create(
                float m11,
                float m12,
                float m21,
                float m22,
                float m31,
                float m32)
            {
                Matrix3x2 result = default;
                Construct(ref result, m11, m12, m21, m22, m31, m32);
                return result;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector2 get_Translation(ref Matrix3x2 self) =>
                OfVector2.Create(self.M31, self.M32);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void set_Translation(ref Matrix3x2 self, Vector2 value)
            {
                self.M31 = value.X;
                self.M32 = value.Y;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static float GetDeterminant(ref Matrix3x2 self) =>
                self.M11 * self.M22 - self.M21 * self.M12;

            public static bool Invert(Matrix3x2 matrix, out Matrix3x2 result)
            {
                float determinant = GetDeterminant(ref matrix);
                bool possible = determinant != 0.0f;
                float inverse = possible ? 1.0f / determinant : float.NaN;
                result = Create(
                    matrix.M22 * inverse,
                    -matrix.M12 * inverse,
                    -matrix.M21 * inverse,
                    matrix.M11 * inverse,
                    (matrix.M21 * matrix.M32 - matrix.M31 * matrix.M22) * inverse,
                    (matrix.M31 * matrix.M12 - matrix.M11 * matrix.M32) * inverse);
                return possible;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Matrix3x2 CreateTranslation(float x, float y) =>
                Create(1.0f, 0.0f, 0.0f, 1.0f, x, y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Matrix3x2 CreateTranslation(Vector2 position) =>
                CreateTranslation(position.X, position.Y);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Matrix3x2 CreateScale(float x, float y) =>
                Create(x, 0.0f, 0.0f, y, 0.0f, 0.0f);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Matrix3x2 CreateScale(float scale) => CreateScale(scale, scale);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Matrix3x2 CreateScale(Vector2 scales) =>
                CreateScale(scales.X, scales.Y);
        }

        partial class OfMatrix4x4
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Matrix4x4 Create(
                Vector3 row1,
                Vector3 row2,
                Vector3 row3,
                Vector3 row4)
            {
                Matrix4x4 result = default;
                result.M11 = row1.X;
                result.M12 = row1.Y;
                result.M13 = row1.Z;
                result.M21 = row2.X;
                result.M22 = row2.Y;
                result.M23 = row2.Z;
                result.M31 = row3.X;
                result.M32 = row3.Y;
                result.M33 = row3.Z;
                result.M41 = row4.X;
                result.M42 = row4.Y;
                result.M43 = row4.Z;
                result.M44 = 1.0f;
                return result;
            }

            public static void Construct(ref Matrix4x4 self, Matrix3x2 value)
            {
                self = default;
                self.M11 = value.M11;
                self.M12 = value.M12;
                self.M21 = value.M21;
                self.M22 = value.M22;
                self.M33 = 1.0f;
                self.M41 = value.M31;
                self.M42 = value.M32;
                self.M44 = 1.0f;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static Vector3 get_Translation(ref Matrix4x4 self) =>
                OfVector3.Create(self.M41, self.M42, self.M43);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public static void set_Translation(ref Matrix4x4 self, Vector3 value)
            {
                self.M41 = value.X;
                self.M42 = value.Y;
                self.M43 = value.Z;
            }

            public static Matrix4x4 Transpose(Matrix4x4 matrix)
            {
                Matrix4x4 result = default;
                result.M11 = matrix.M11;
                result.M12 = matrix.M21;
                result.M13 = matrix.M31;
                result.M14 = matrix.M41;
                result.M21 = matrix.M12;
                result.M22 = matrix.M22;
                result.M23 = matrix.M32;
                result.M24 = matrix.M42;
                result.M31 = matrix.M13;
                result.M32 = matrix.M23;
                result.M33 = matrix.M33;
                result.M34 = matrix.M43;
                result.M41 = matrix.M14;
                result.M42 = matrix.M24;
                result.M43 = matrix.M34;
                result.M44 = matrix.M44;
                return result;
            }

            public static float GetDeterminant(ref Matrix4x4 self)
            {
                float s0 = self.M11 * self.M22 - self.M21 * self.M12;
                float s1 = self.M11 * self.M23 - self.M21 * self.M13;
                float s2 = self.M11 * self.M24 - self.M21 * self.M14;
                float s3 = self.M12 * self.M23 - self.M22 * self.M13;
                float s4 = self.M12 * self.M24 - self.M22 * self.M14;
                float s5 = self.M13 * self.M24 - self.M23 * self.M14;
                float c5 = self.M33 * self.M44 - self.M43 * self.M34;
                float c4 = self.M32 * self.M44 - self.M42 * self.M34;
                float c3 = self.M32 * self.M43 - self.M42 * self.M33;
                float c2 = self.M31 * self.M44 - self.M41 * self.M34;
                float c1 = self.M31 * self.M43 - self.M41 * self.M33;
                float c0 = self.M31 * self.M42 - self.M41 * self.M32;
                return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
            }

            public static bool Invert(Matrix4x4 matrix, out Matrix4x4 result)
            {
                // The determinants of 2 x 2 cells of the upper and of the lower half
                float s0 = matrix.M11 * matrix.M22 - matrix.M21 * matrix.M12;
                float s1 = matrix.M11 * matrix.M23 - matrix.M21 * matrix.M13;
                float s2 = matrix.M11 * matrix.M24 - matrix.M21 * matrix.M14;
                float s3 = matrix.M12 * matrix.M23 - matrix.M22 * matrix.M13;
                float s4 = matrix.M12 * matrix.M24 - matrix.M22 * matrix.M14;
                float s5 = matrix.M13 * matrix.M24 - matrix.M23 * matrix.M14;
                float c5 = matrix.M33 * matrix.M44 - matrix.M43 * matrix.M34;
                float c4 = matrix.M32 * matrix.M44 - matrix.M42 * matrix.M34;
                float c3 = matrix.M32 * matrix.M43 - matrix.M42 * matrix.M33;
                float c2 = matrix.M31 * matrix.M44 - matrix.M41 * matrix.M34;
                float c1 = matrix.M31 * matrix.M43 - matrix.M41 * matrix.M33;
                float c0 = matrix.M31 * matrix.M42 - matrix.M41 * matrix.M32;

                float determinant =
                    s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
                bool possible = determinant != 0.0f;
                float inverse = possible ? 1.0f / determinant : float.NaN;

                result = default;
                result.M11 = inverse *
                    (matrix.M22 * c5 - matrix.M23 * c4 + matrix.M24 * c3);
                result.M12 = inverse *
                    (matrix.M13 * c4 - matrix.M12 * c5 - matrix.M14 * c3);
                result.M13 = inverse *
                    (matrix.M42 * s5 - matrix.M43 * s4 + matrix.M44 * s3);
                result.M14 = inverse *
                    (matrix.M33 * s4 - matrix.M32 * s5 - matrix.M34 * s3);
                result.M21 = inverse *
                    (matrix.M23 * c2 - matrix.M21 * c5 - matrix.M24 * c1);
                result.M22 = inverse *
                    (matrix.M11 * c5 - matrix.M13 * c2 + matrix.M14 * c1);
                result.M23 = inverse *
                    (matrix.M43 * s2 - matrix.M41 * s5 - matrix.M44 * s1);
                result.M24 = inverse *
                    (matrix.M31 * s5 - matrix.M33 * s2 + matrix.M34 * s1);
                result.M31 = inverse *
                    (matrix.M21 * c4 - matrix.M22 * c2 + matrix.M24 * c0);
                result.M32 = inverse *
                    (matrix.M12 * c2 - matrix.M11 * c4 - matrix.M14 * c0);
                result.M33 = inverse *
                    (matrix.M41 * s4 - matrix.M42 * s2 + matrix.M44 * s0);
                result.M34 = inverse *
                    (matrix.M32 * s2 - matrix.M31 * s4 - matrix.M34 * s0);
                result.M41 = inverse *
                    (matrix.M22 * c1 - matrix.M21 * c3 - matrix.M23 * c0);
                result.M42 = inverse *
                    (matrix.M11 * c3 - matrix.M12 * c1 + matrix.M13 * c0);
                result.M43 = inverse *
                    (matrix.M42 * s1 - matrix.M41 * s3 - matrix.M43 * s0);
                result.M44 = inverse *
                    (matrix.M31 * s3 - matrix.M32 * s1 + matrix.M33 * s0);
                return possible;
            }

            public static Matrix4x4 CreateTranslation(float x, float y, float z) =>
                Create(
                    OfVector3.get_UnitX(),
                    OfVector3.get_UnitY(),
                    OfVector3.get_UnitZ(),
                    OfVector3.Create(x, y, z));

            public static Matrix4x4 CreateTranslation(Vector3 position) =>
                CreateTranslation(position.X, position.Y, position.Z);

            public static Matrix4x4 CreateScale(float x, float y, float z) =>
                Create(
                    OfVector3.Create(x, 0.0f, 0.0f),
                    OfVector3.Create(0.0f, y, 0.0f),
                    OfVector3.Create(0.0f, 0.0f, z),
                    default);

            public static Matrix4x4 CreateScale(Vector3 scales) =>
                CreateScale(scales.X, scales.Y, scales.Z);

            public static Matrix4x4 CreateScale(float scale) =>
                CreateScale(scale, scale, scale);

            public static Matrix4x4 CreateRotationX(float radians)
            {
                float s = MathF.Sin(radians);
                float c = MathF.Cos(radians);
                return Create(
                    OfVector3.get_UnitX(),
                    OfVector3.Create(0.0f, c, s),
                    OfVector3.Create(0.0f, -s, c),
                    default);
            }

            public static Matrix4x4 CreateRotationY(float radians)
            {
                float s = MathF.Sin(radians);
                float c = MathF.Cos(radians);
                return Create(
                    OfVector3.Create(c, 0.0f, -s),
                    OfVector3.get_UnitY(),
                    OfVector3.Create(s, 0.0f, c),
                    default);
            }

            public static Matrix4x4 CreateRotationZ(float radians)
            {
                float s = MathF.Sin(radians);
                float c = MathF.Cos(radians);
                return Create(
                    OfVector3.Create(c, s, 0.0f),
                    OfVector3.Create(-s, c, 0.0f),
                    OfVector3.get_UnitZ(),
                    default);
            }

            public static Matrix4x4 CreateFromQuaternion(Quaternion q)
            {
                float xx = q.X * q.X;
                float yy = q.Y * q.Y;
                float zz = q.Z * q.Z;
                float xy = q.X * q.Y;
                float wz = q.Z * q.W;
                float xz = q.Z * q.X;
                float wy = q.Y * q.W;
                float yz = q.Y * q.Z;
                float wx = q.X * q.W;
                return Create(
                    OfVector3.Create(
                        1.0f - 2.0f * (yy + zz),
                        2.0f * (xy + wz),
                        2.0f * (xz - wy)),
                    OfVector3.Create(
                        2.0f * (xy - wz),
                        1.0f - 2.0f * (zz + xx),
                        2.0f * (yz + wx)),
                    OfVector3.Create(
                        2.0f * (xz + wy),
                        2.0f * (yz - wx),
                        1.0f - 2.0f * (yy + xx)),
                    default);
            }

            public static Matrix4x4 CreateFromAxisAngle(Vector3 axis, float angle) =>
                CreateFromQuaternion(OfQuaternion.CreateFromAxisAngle(axis, angle));

            public static Matrix4x4 CreateFromYawPitchRoll(
                float yaw,
                float pitch,
                float roll) =>
                CreateFromQuaternion(
                    OfQuaternion.CreateFromYawPitchRoll(yaw, pitch, roll));

            public static Matrix4x4 CreateLookAt(
                Vector3 cameraPosition,
                Vector3 cameraTarget,
                Vector3 cameraUpVector)
            {
                var z = OfVector3.Normalize(
                    OfVector3.op_Subtraction(cameraPosition, cameraTarget));
                var x = OfVector3.Normalize(OfVector3.Cross(cameraUpVector, z));
                var y = OfVector3.Cross(z, x);
                return Create(
                    OfVector3.Create(x.X, y.X, z.X),
                    OfVector3.Create(x.Y, y.Y, z.Y),
                    OfVector3.Create(x.Z, y.Z, z.Z),
                    OfVector3.Create(
                        -OfVector3.Dot(x, cameraPosition),
                        -OfVector3.Dot(y, cameraPosition),
                        -OfVector3.Dot(z, cameraPosition)));
            }
        }

        #endregion
    }
}
