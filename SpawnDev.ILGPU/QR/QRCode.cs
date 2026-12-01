using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.Rendering;
using SpawnDev.SpawnJS.JSObjects;
using static SpawnDev.ILGPU.QR.QRTables;
// SpawnJS declares this WebGPU typedef as a global using, which is visible only inside SpawnJS.
using GPUCopyExternalImageSource = SpawnDev.SpawnJS.Union<SpawnDev.SpawnJS.JSObjects.ImageBitmap, SpawnDev.SpawnJS.JSObjects.ImageData, SpawnDev.SpawnJS.JSObjects.HTMLImageElement, SpawnDev.SpawnJS.JSObjects.HTMLVideoElement, SpawnDev.SpawnJS.JSObjects.VideoFrame, SpawnDev.SpawnJS.JSObjects.HTMLCanvasElement, SpawnDev.SpawnJS.JSObjects.OffscreenCanvas>;

namespace SpawnDev.ILGPU.QR;

/// <summary>
/// GPU-accelerated QR code generation for SpawnDev.ILGPU.
/// Supports all 40 QR versions, 4 error correction levels,
/// GPU-rendered output with optional logo overlay.
///
/// Usage:
///   // Simple — CPU encode + CPU render
///   var (pixels, w, h) = QRCode.Generate("https://hub.spawndev.com", moduleSize: 10);
///
///   // GPU-accelerated render
///   var (pixels, w, h) = await QRCode.GenerateAsync(accelerator, "https://hub.spawndev.com");
///
///   // With logo overlay (requires EC level H)
///   var (pixels, w, h) = await QRCode.GenerateWithLogoAsync(
///       accelerator, "https://hub.spawndev.com", logoPixels, logoW, logoH);
/// </summary>
public static class QRCode
{
    /// <summary>
    /// Generate a QR code and render to pixels (CPU).
    /// </summary>
    /// <param name="text">Text/URL to encode.</param>
    /// <param name="ecLevel">Error correction level (default M, use H for logo).</param>
    /// <param name="moduleSize">Pixels per QR module.</param>
    /// <param name="quietZone">White border in modules (standard: 4).</param>
    /// <param name="darkColor">Dark module ARGB color.</param>
    /// <param name="lightColor">Light module ARGB color.</param>
    /// <returns>ARGB pixel buffer and dimensions.</returns>
    public static (byte[] pixels, int width, int height) Generate(
        string text,
        ECLevel ecLevel = ECLevel.M,
        int moduleSize = 10,
        int quietZone = 4,
        uint darkColor = 0xFF000000,
        uint lightColor = 0xFFFFFFFF)
    {
        var modules = QREncoder.Encode(text, ecLevel);
        return QRRenderer.RenderCpu(modules, moduleSize, quietZone, darkColor, lightColor);
    }

    /// <summary>
    /// Generate a QR code and render to pixels (GPU-accelerated).
    /// </summary>
    public static async Task<(byte[] pixels, int width, int height)> GenerateAsync(
        Accelerator accelerator,
        string text,
        ECLevel ecLevel = ECLevel.M,
        int moduleSize = 10,
        int quietZone = 4,
        uint darkColor = 0xFF000000,
        uint lightColor = 0xFFFFFFFF)
    {
        var modules = QREncoder.Encode(text, ecLevel);
        return await QRRenderer.RenderAsync(accelerator, modules, moduleSize, quietZone, darkColor, lightColor);
    }

    /// <summary>
    /// Generate a QR code with logo overlay (GPU-accelerated).
    /// Automatically uses EC level H for maximum error correction (30% redundancy),
    /// allowing the center to be obscured by the logo while remaining scannable.
    /// </summary>
    /// <param name="accelerator">GPU accelerator.</param>
    /// <param name="text">Text/URL to encode.</param>
    /// <param name="logoPixels">Logo ARGB pixels.</param>
    /// <param name="logoWidth">Logo width in pixels.</param>
    /// <param name="logoHeight">Logo height in pixels.</param>
    /// <param name="moduleSize">Pixels per QR module.</param>
    /// <param name="quietZone">White border in modules.</param>
    /// <param name="logoPadding">White padding around logo in pixels.</param>
    /// <param name="darkColor">Dark module ARGB color.</param>
    /// <param name="lightColor">Light module ARGB color.</param>
    /// <returns>ARGB pixel buffer and dimensions.</returns>
    public static async Task<(byte[] pixels, int width, int height)> GenerateWithLogoAsync(
        Accelerator accelerator,
        string text,
        byte[] logoPixels,
        int logoWidth,
        int logoHeight,
        int moduleSize = 10,
        int quietZone = 4,
        int logoPadding = 4,
        uint darkColor = 0xFF000000,
        uint lightColor = 0xFFFFFFFF)
    {
        // Force EC level H for logo overlay (30% error correction)
        var modules = QREncoder.Encode(text, ECLevel.H);
        var (pixels, w, h) = await QRRenderer.RenderAsync(
            accelerator, modules, moduleSize, quietZone, darkColor, lightColor);

        QRRenderer.ApplyLogo(pixels, w, logoPixels, logoWidth, logoHeight, logoPadding);

        return (pixels, w, h);
    }

    /// <summary>
    /// Generate a QR code with logo overlay (CPU fallback).
    /// </summary>
    public static (byte[] pixels, int width, int height) GenerateWithLogo(
        string text,
        byte[] logoPixels,
        int logoWidth,
        int logoHeight,
        int moduleSize = 10,
        int quietZone = 4,
        int logoPadding = 4,
        uint darkColor = 0xFF000000,
        uint lightColor = 0xFFFFFFFF)
    {
        var modules = QREncoder.Encode(text, ECLevel.H);
        var (pixels, w, h) = QRRenderer.RenderCpu(modules, moduleSize, quietZone, darkColor, lightColor);
        QRRenderer.ApplyLogo(pixels, w, logoPixels, logoWidth, logoHeight, logoPadding);
        return (pixels, w, h);
    }

    /// <summary>
    /// Decode a QR code from RGBA pixel data (CPU).
    /// </summary>
    /// <param name="pixels">RGBA pixel buffer (4 bytes per pixel).</param>
    /// <param name="width">Image width.</param>
    /// <param name="height">Image height.</param>
    /// <returns>Decoded text, or null if no QR code found.</returns>
    public static string? Decode(byte[] pixels, int width, int height)
    {
        return QRDecoder.Decode(pixels, width, height);
    }

    /// <summary>
    /// Decode a QR code from RGBA pixel data (GPU-accelerated).
    /// </summary>
    public static async Task<string?> DecodeAsync(Accelerator accelerator, byte[] pixels, int width, int height)
    {
        return await QRDecoder.DecodeAsync(accelerator, pixels, width, height);
    }

    /// <summary>Decode a QR code's raw payload bytes from RGBA pixel data (CPU). Null if no QR code found.</summary>
    public static byte[]? DecodeBytes(byte[] pixels, int width, int height) => QRDecoder.DecodeBytes(pixels, width, height);

    /// <summary>Decode a QR code's raw payload bytes from RGBA pixel data (GPU-accelerated). Null if no QR code found.</summary>
    public static Task<byte[]?> DecodeBytesAsync(Accelerator accelerator, byte[] pixels, int width, int height) =>
        QRDecoder.DecodeBytesAsync(accelerator, pixels, width, height);

    // ---------------------------------------------------------------- JS image types (browser backends)

    /// <summary>
    /// Decode a QR code straight from a browser image source: a playing <c>&lt;video&gt;</c> (a camera stream), an
    /// <c>&lt;img&gt;</c>, a canvas, an <see cref="OffscreenCanvas"/>, an <see cref="ImageBitmap"/>, a <see cref="VideoFrame"/>
    /// or an <see cref="ImageData"/>. On WebGPU the pixels go source -> texture -> buffer on the GPU; WebGL and Wasm go through
    /// a 2D canvas JS-side. The frame never enters the .NET heap. Pass the source's natural size (<c>videoWidth</c> /
    /// <c>videoHeight</c> for a video) and, in a scan loop, one <paramref name="copier"/> reused across frames.
    /// </summary>
    public static Task<string?> DecodeAsync(Accelerator accelerator, GPUCopyExternalImageSource source, int width, int height,
        IExternalImageCopier? copier = null) => QRDecoder.DecodeAsync(accelerator, source, width, height, copier);

    /// <summary>The raw payload bytes of a QR code in a browser image source (see the string overload). Null if no QR code found.</summary>
    public static Task<byte[]?> DecodeBytesAsync(Accelerator accelerator, GPUCopyExternalImageSource source, int width, int height,
        IExternalImageCopier? copier = null) => QRDecoder.DecodeBytesAsync(accelerator, source, width, height, copier);

    /// <summary>Decode a QR code from canvas pixels (<c>ctx.getImageData(...)</c>); the bytes go JS -> device, never through .NET.</summary>
    public static Task<string?> DecodeAsync(Accelerator accelerator, ImageData image) => QRDecoder.DecodeAsync(accelerator, image);

    /// <summary>The raw payload bytes of a QR code in canvas pixels. Null if no QR code found.</summary>
    public static Task<byte[]?> DecodeBytesAsync(Accelerator accelerator, ImageData image) => QRDecoder.DecodeBytesAsync(accelerator, image);

    /// <summary>Decode a QR code from a JS typed array of RGBA bytes (4 per pixel); the bytes go JS -> device, never through .NET.</summary>
    public static Task<string?> DecodeAsync(Accelerator accelerator, TypedArray rgba, int width, int height) =>
        QRDecoder.DecodeAsync(accelerator, rgba, width, height);

    /// <summary>The raw payload bytes of a QR code in a JS typed array of RGBA bytes. Null if no QR code found.</summary>
    public static Task<byte[]?> DecodeBytesAsync(Accelerator accelerator, TypedArray rgba, int width, int height) =>
        QRDecoder.DecodeBytesAsync(accelerator, rgba, width, height);

    /// <summary>Decode a QR code from packed RGBA pixels already on the device (R in the low byte).</summary>
    public static Task<string?> DecodeAsync(Accelerator accelerator, ArrayView1D<int, Stride1D.Dense> rgba, int width, int height) =>
        QRDecoder.DecodeAsync(accelerator, rgba, width, height);

    /// <summary>The raw payload bytes of a QR code in packed RGBA pixels already on the device. Null if no QR code found.</summary>
    public static Task<byte[]?> DecodeBytesAsync(Accelerator accelerator, ArrayView1D<int, Stride1D.Dense> rgba, int width, int height) =>
        QRDecoder.DecodeBytesAsync(accelerator, rgba, width, height);

    /// <summary>
    /// Generate a QR code as packed RGBA pixels in a new device buffer (R in the low byte), ready for
    /// <see cref="ICanvasRenderer.PresentAsync(MemoryBuffer2D{uint, Stride2D.DenseX})"/> with no readback. Colors are ARGB as
    /// everywhere else in this API. The caller owns (disposes) the buffer.
    /// </summary>
    public static MemoryBuffer2D<uint, Stride2D.DenseX> GenerateToDevice(
        Accelerator accelerator, string text, ECLevel ecLevel = ECLevel.M, int moduleSize = 10, int quietZone = 4,
        uint darkColor = 0xFF000000, uint lightColor = 0xFFFFFFFF) =>
        QRRenderer.RenderToDevice(accelerator, QREncoder.Encode(text, ecLevel), moduleSize, quietZone, darkColor, lightColor);

    /// <summary>
    /// Generate a QR code as a canvas <see cref="ImageData"/> (RGBA bytes, for <c>ctx.putImageData</c>): rendered on the GPU,
    /// read back device -> JS without entering the .NET heap. Colors are ARGB as everywhere else in this API.
    /// </summary>
    public static Task<ImageData> GenerateImageDataAsync(
        Accelerator accelerator, string text, ECLevel ecLevel = ECLevel.M, int moduleSize = 10, int quietZone = 4,
        uint darkColor = 0xFF000000, uint lightColor = 0xFFFFFFFF) =>
        RenderImageDataAsync(accelerator, QREncoder.Encode(text, ecLevel), moduleSize, quietZone, darkColor, lightColor);

    /// <summary>
    /// Render a module matrix (<see cref="EncodeMatrix(string, ECLevel)"/> or <see cref="EncodeMatrix(byte[], ECLevel)"/>) as a
    /// canvas <see cref="ImageData"/>: rendered on the GPU, read back device -> JS.
    /// </summary>
    public static async Task<ImageData> RenderImageDataAsync(
        Accelerator accelerator, bool[,] modules, int moduleSize = 10, int quietZone = 4,
        uint darkColor = 0xFF000000, uint lightColor = 0xFFFFFFFF)
    {
        using var pixels = QRRenderer.RenderToDevice(accelerator, modules, moduleSize, quietZone, darkColor, lightColor);
        return await ToImageDataAsync(pixels);
    }

    /// <summary>
    /// Generate a QR code with a logo in the middle as a canvas <see cref="ImageData"/>. Uses EC level H (30% redundancy), so
    /// the logo may cover the center. The logo (an <see cref="ImageData"/>) goes JS -> device and is composited on the GPU.
    /// Keep it under about a quarter of the code's area.
    /// </summary>
    public static async Task<ImageData> GenerateImageDataWithLogoAsync(
        Accelerator accelerator, string text, ImageData logo, int moduleSize = 10, int quietZone = 4, int logoPadding = 4,
        uint darkColor = 0xFF000000, uint lightColor = 0xFFFFFFFF)
    {
        int logoW = (int)logo.Width, logoH = (int)logo.Height;
        using var pixels = QRRenderer.RenderToDevice(accelerator, QREncoder.Encode(text, ECLevel.H), moduleSize, quietZone, darkColor, lightColor);
        using var logoBuf = accelerator.Allocate1D<int>((long)logoW * logoH);
        if (((IArrayView)logoBuf).Buffer is not IBrowserMemoryBuffer browser)
            throw new NotSupportedException($"A JS logo needs a browser accelerator (WebGPU, WebGL or Wasm), not {accelerator.AcceleratorType}.");
        using (var data = logo.Data) browser.CopyFromJS(data);
        QRRenderer.ApplyLogoOnDevice(accelerator, pixels.View.AsContiguous(), (int)pixels.Extent.X, logoBuf.View, logoW, logoH, logoPadding);
        return await ToImageDataAsync(pixels);
    }

    /// <summary>A packed RGBA device image as <see cref="ImageData"/>, read back device -> JS (an owned copy, not a view).</summary>
    private static async Task<ImageData> ToImageDataAsync(MemoryBuffer2D<uint, Stride2D.DenseX> pixels)
    {
        int w = (int)pixels.Extent.X, h = (int)pixels.Extent.Y;
        using var bytes = await pixels.CopyToHostUint8ArrayAsync(0, (long)w * h * 4);
        using var backing = bytes.Buffer;
        using var clamped = new Uint8ClampedArray(backing, bytes.ByteOffset, (long)w * h * 4);
        return new ImageData(clamped, w, h);
    }

    /// <summary>
    /// Encode text to a QR code module matrix (no rendering).
    /// Returns true = dark, false = light. Text made only of digits, or only of the alphanumeric characters
    /// (0-9 A-Z space $ % * + - . / :), uses the denser numeric / alphanumeric mode; anything else is UTF-8 in byte mode.
    /// </summary>
    public static bool[,] EncodeMatrix(string text, ECLevel ecLevel = ECLevel.M)
    {
        return QREncoder.Encode(text, ecLevel);
    }

    /// <summary>
    /// Encode raw bytes (byte mode, exactly as given) to a QR code module matrix. Read them back with
    /// <see cref="DecodeBytes(byte[], int, int)"/> / <c>DecodeBytesAsync</c>: a binary payload costs 8 bits a byte, half
    /// of its hex text.
    /// </summary>
    public static bool[,] EncodeMatrix(byte[] data, ECLevel ecLevel = ECLevel.M) => QREncoder.Encode(data, ecLevel);

    /// <summary>
    /// Get the QR code module count for the given text and EC level.
    /// </summary>
    public static int GetModuleCount(string text, ECLevel ecLevel = ECLevel.M)
    {
        return QREncoder.GetSize(text, ecLevel);
    }

    /// <summary>Get the QR code module count for raw bytes (byte mode) at the given EC level.</summary>
    public static int GetModuleCount(byte[] data, ECLevel ecLevel = ECLevel.M) => QREncoder.GetSize(data, ecLevel);
}
