using System.Diagnostics;
using System.Text.Json;
using Microsoft.Playwright;

namespace PlaywrightMultiTest;

/// <summary>
/// PMT_REMOTE=browserstack: the browser lanes run in a BrowserStack Automate browser instead of local Chrome, for
/// hardware we do not have (Apple Silicon / Metal: the 5.4.74 demo failed 29 tests there, 2026-12-14) and to take browser
/// lanes off the local machines. Playwright connects to BrowserStack's CDP endpoint; the published test app is still
/// served by PMT's local https server, which the remote browser reaches through BrowserStack Local (the tunnel).
/// <para>
/// Credentials: BROWSERSTACK_USERNAME / BROWSERSTACK_ACCESS_KEY (process or user environment; TJ's sponsored plan, 5
/// desktop parallels). PMT_BS_CAPS: JSON merged over the defaults (latest macOS, latest Chrome), e.g.
/// <c>{"os":"Windows","os_version":"11"}</c>. PMT_BS_LOCAL: path of BrowserStackLocal.exe
/// (default D:\users\tj\Tools\BrowserStackLocal\BrowserStackLocal.exe).
/// </para>
/// </summary>
internal static class BrowserStackRemote
{
    static Process? _local;
    static string? _user, _key, _localId;

    /// <summary>PMT_BS_SESSIONS: how many BrowserStack browsers run the browser lanes in parallel, one test class per lane
    /// spread over them (default 4 of the plan's 5 parallels, leaving one for the rest of the team; 1 = one session).</summary>
    public static int Sessions =>
        int.TryParse(Env("PMT_BS_SESSIONS"), out var n) && n > 0 ? Math.Min(n, 5) : 4;

    public static bool Enabled =>
        string.Equals(Environment.GetEnvironmentVariable("PMT_REMOTE"), "browserstack", StringComparison.OrdinalIgnoreCase);

    static string? Env(string name) =>
        Environment.GetEnvironmentVariable(name) ?? Environment.GetEnvironmentVariable(name, EnvironmentVariableTarget.User);

    /// <summary>Starts the tunnel, connects to a BrowserStack browser and opens a context that accepts the local
    /// server's self-signed certificate.</summary>
    public static async Task<(IBrowser Browser, IBrowserContext Context)> ConnectAsync(IPlaywright playwright, Action<string> log)
    {
        _user = Env("BROWSERSTACK_USERNAME") ?? throw new InvalidOperationException("PMT_REMOTE=browserstack needs BROWSERSTACK_USERNAME");
        _key = Env("BROWSERSTACK_ACCESS_KEY") ?? throw new InvalidOperationException("PMT_REMOTE=browserstack needs BROWSERSTACK_ACCESS_KEY");
        _localId = "pmt-" + Guid.NewGuid().ToString("N")[..12];
        await StartLocalAsync(_key, _localId, log).ConfigureAwait(false);
        return await OpenSessionAsync(playwright, log, "main").ConfigureAwait(false);
    }

    /// <summary>One more BrowserStack browser through the tunnel <see cref="ConnectAsync"/> started (a lane of its own).</summary>
    public static async Task<(IBrowser Browser, IBrowserContext Context)> OpenSessionAsync(IPlaywright playwright, Action<string> log, string label)
    {
        if (_user == null || _key == null || _localId == null)
            throw new InvalidOperationException("BrowserStackRemote.ConnectAsync has not run");
        string user = _user, key = _key, localId = _localId;

        var caps = new Dictionary<string, object?>
        {
            ["browser"] = "chrome",
            ["browser_version"] = "latest",
            ["os"] = "OS X",
            ["os_version"] = "Golden Gate",
            ["name"] = "SpawnDev.ILGPU PlaywrightMultiTest " + label,
            ["build"] = "PMT " + DateTime.Now.ToString("yyyy-MM-dd"),
            ["browserstack.idleTimeout"] = "300",
        };
        var extra = Env("PMT_BS_CAPS");
        if (!string.IsNullOrWhiteSpace(extra))
            foreach (var kv in JsonSerializer.Deserialize<Dictionary<string, JsonElement>>(extra)!)
                caps[kv.Key] = kv.Value.ValueKind == JsonValueKind.String ? kv.Value.GetString() : kv.Value.ToString();
        string where = $"{caps["os"]} {caps["os_version"]}, {caps["browser"]} {caps["browser_version"]}";
        caps["browserstack.username"] = user;
        caps["browserstack.accessKey"] = key;
        caps["browserstack.local"] = "true";
        caps["browserstack.localIdentifier"] = localId;
        var v = typeof(IPlaywright).Assembly.GetName().Version!;
        caps["client.playwrightVersion"] = $"{v.Major}.{v.Minor}.{Math.Max(0, v.Build)}";

        string endpoint = "wss://cdp.browserstack.com/playwright?caps=" + Uri.EscapeDataString(JsonSerializer.Serialize(caps));
        log($"BrowserStack [{label}]: connecting ({where}, Playwright {caps["client.playwrightVersion"]})...");
        var browser = await playwright.Chromium.ConnectAsync(endpoint, new BrowserTypeConnectOptions { Timeout = 180000 }).ConfigureAwait(false);
        var context = await browser.NewContextAsync(new BrowserNewContextOptions { IgnoreHTTPSErrors = true }).ConfigureAwait(false);
        log($"BrowserStack [{label}]: connected ({browser.Version}).");
        return (browser, context);
    }

    static async Task StartLocalAsync(string key, string localId, Action<string> log)
    {
        string exe = Env("PMT_BS_LOCAL") ?? @"D:\users\tj\Tools\BrowserStackLocal\BrowserStackLocal.exe";
        if (!File.Exists(exe))
            throw new FileNotFoundException($"BrowserStack Local not found at {exe} (PMT_BS_LOCAL)");
        var psi = new ProcessStartInfo(exe)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };
        psi.ArgumentList.Add("--key"); psi.ArgumentList.Add(key);
        psi.ArgumentList.Add("--local-identifier"); psi.ArgumentList.Add(localId);
        psi.ArgumentList.Add("--force-local");
        var ready = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var local = _local = new Process { StartInfo = psi, EnableRaisingEvents = true };
        local.OutputDataReceived += (_, e) =>
        {
            if (e.Data == null) return;
            if (e.Data.Contains("You can now access your local server", StringComparison.OrdinalIgnoreCase)) ready.TrySetResult(true);
            else if (e.Data.Contains("[ERROR]", StringComparison.OrdinalIgnoreCase) || e.Data.Contains("Error:", StringComparison.Ordinal))
                ready.TrySetException(new InvalidOperationException("BrowserStack Local: " + e.Data.Replace(key, "***")));
        };
        // its own process, not _local: Stop() sets that to null while this runs, and an exception here ends the test host (exit code 1 after a
        // run without failures, 2026-12-20)
        local.Exited += (_, _) => ready.TrySetException(new InvalidOperationException($"BrowserStack Local exited (code {local.ExitCode})"));
        log($"BrowserStack: starting Local ({localId})...");
        local.Start();
        local.BeginOutputReadLine();
        local.BeginErrorReadLine();
        await ready.Task.WaitAsync(TimeSpan.FromSeconds(60)).ConfigureAwait(false);
        log("BrowserStack: Local tunnel up.");
    }

    /// <summary>Stops the tunnel this process started (only that one: by its own Process object).</summary>
    public static void Stop()
    {
        try { if (_local is { HasExited: false }) _local.Kill(entireProcessTree: true); } catch { }
        _local = null;
    }
}
