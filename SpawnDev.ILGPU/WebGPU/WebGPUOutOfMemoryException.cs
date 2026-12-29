namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// The browser had no memory for something the page created on the device (a <c>GPUOutOfMemoryError</c>). WebGPU says so later and not where the memory was asked for, so this is thrown by the next wait for the
    /// device or the next read from it, like any other error of the device. The buffer that got no memory cannot be used: what was to be in it is lost.
    /// <para>Chrome on Windows often gives no error on a full card. It moves memory to the computer's own instead, and everything gets slow.</para>
    /// </summary>
    public sealed class WebGPUOutOfMemoryException : System.InvalidOperationException
    {
        /// <summary>Creates the exception with the browser's text.</summary>
        public WebGPUOutOfMemoryException(string message) : base(message) { }
    }
}
