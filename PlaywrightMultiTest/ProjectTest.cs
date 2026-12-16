using Microsoft.Playwright;
using Microsoft.Testing.Platform.Requests;
using PlaywrightMultiTest;
using SpawnDev.UnitTesting;

public class ProjectTest
{
    public TestableProject Project { get; }
    public string Name { get; }
    public string? TestClassName { get; }
    public string? TestTypeName { get; }
    public string? TestMethodName { get; }
    public string? TestPageUrl { get; }
    public TestResult Result { get; set; }
    public string? ResultMessage { get; set; }
    /// <summary>True when the last browser run left its row without any result: the page's .NET runtime is presumed dead
    /// (e.g. a Mono assertion), so the lane recycles the page before the next test.</summary>
    public bool PageRuntimeDead { get; set; }

    /// <summary>
    /// The browser test's own time limit in ms from its row's data-test-timeout (TestMethodAttribute.Timeout, written by
    /// SpawnDev.UnitTesting 2.5.8 / Browser 2.7.2 and later); 0 = not declared (older UnitTesting) or the page default.
    /// REPORTED, NOT HONORED: the harness caps stay flat (done-wait 600 s, hung-page 720 s) whatever a test declares. TJ's
    /// rule (2026-09-08, recorded in ML's PMT): "We don't increase timeouts unless we are sure the code is 100% correct and
    /// as performant as we can make it. Timeouts are there to make sure nothing is going wrong, not to allow bad code to
    /// pass." A test that cannot finish inside the cap is a finding. (b07012b, 2026-11-15, had made the waits at least the
    /// declared limit; that quietly undid the rule and was reverted 2026-11-23.)
    /// </summary>
    public int DeclaredTimeoutMs { get; set; }
    public Func<IPage, Task> TestFunc { get; set; }
    public ProjectTest(TestableProject testableProject, string name)
    {
        Project = testableProject;
        Name = name;
        SetSuccess();
    }
    public ProjectTest(TestableProject testableProject, string typeName, string methodName, string testPage = "")
    {
        Project = testableProject;
        TestTypeName = typeName;
        TestMethodName = methodName;
        Name = $"{TestTypeName}.{TestMethodName}";
        TestClassName = $"{TestTypeName}-{TestMethodName}";
        TestPageUrl = testPage;
        TestFunc = SinglePassRun ? RunTestSinglePass : RunTest;
    }
    public void SetSuccess()
    {
        Result = TestResult.Success;
        TestFunc = (page) => Task.CompletedTask;
    }
    public void SetError(string? err = null)
    {
        Result = TestResult.Error;
        TestFunc = async (page) =>
        {
            throw new Exception(string.IsNullOrWhiteSpace(err) ? "Failed" : err);
        };
    }
    public void SetDefault()
    {
        TestFunc = (page) => SinglePassRun ? RunTestSinglePass(page) : RunTest(page);
    }

    /// <summary>
    /// PMT_REMOTE=browserstack (or PMT_FAST_RUN=1): each browser test is ONE page evaluation (wait for Run, click, wait
    /// for the result, read the row and the error panel) instead of ~10 Playwright round trips. Over the internet each round
    /// trip costs ~60-100 ms, so a BrowserStack lane spent ~0.8 s per test in the harness (2026-12-14). Same result rules as
    /// <see cref="RunTest"/>.
    /// </summary>
    public static bool SinglePassRun { get; } =
        string.Equals(Environment.GetEnvironmentVariable("PMT_REMOTE"), "browserstack", StringComparison.OrdinalIgnoreCase)
        || Environment.GetEnvironmentVariable("PMT_FAST_RUN") == "1";

    const string SinglePassScript = @"async ({ sel, timeoutMs }) => {
        const q = () => document.querySelector(sel);
        const runBtn = r => r ? [...r.querySelectorAll('button')].find(b => b.textContent.trim() === 'Run') : null;
        const errEl = () => document.getElementById('blazor-error-ui');
        const errVisible = () => { const e = errEl(); return e != null && getComputedStyle(e).display !== 'none'; };
        const sleep = ms => new Promise(r => setTimeout(r, ms));
        const had = errVisible();
        let t = performance.now();
        for (;;) {
            const b = runBtn(q());
            if (b && !b.disabled) break;
            if (performance.now() - t > 30000) return { notReady: true };
            await sleep(20);
        }
        const row = q();
        const stateBefore = row.querySelector('.test-state')?.textContent ?? null;
        const classBefore = row.getAttribute('class');
        runBtn(row).click();
        t = performance.now();
        for (;;) {
            const r = q(); const b = runBtn(r);
            const changed = r != null && ((r.querySelector('.test-state')?.textContent ?? null) !== stateBefore || r.getAttribute('class') !== classBefore);
            if (b && !b.disabled && (changed || performance.now() - t > 2000)) break;
            if (performance.now() - t > timeoutMs) return { timeout: true };
            await sleep(b && b.disabled ? 25 : 10);
        }
        const r = q();
        const ev = errVisible();
        return { had, stateBefore, classBefore, state: r.querySelector('.test-state')?.textContent ?? null,
                 cls: r.getAttribute('class') ?? '', errVisible: ev, errText: ev ? (errEl().innerText || '') : null };
    }";

    public async Task RunTestSinglePass(IPage page)
    {
        try
        {
            var rowSelector = $"tr.{TestClassName}";
            if (page.Url != TestPageUrl)
            {
                await page.GotoAsync(TestPageUrl);
                await page.WaitForSelectorAsync(rowSelector, new() { Timeout = 30000 });
            }
            var consoleErrors = new List<string>();
            var consoleWarnings = new List<string>();
            void OnConsole(object? sender, IConsoleMessage msg)
            {
                if (msg.Type == "error") lock (consoleErrors) consoleErrors.Add(msg.Text);
                else if (msg.Type == "warning") lock (consoleWarnings) consoleWarnings.Add(msg.Text);
            }
            page.Console += OnConsole;
            var doneTimeoutMs = int.TryParse(Environment.GetEnvironmentVariable("PMT_BROWSER_DONE_TIMEOUT_SEC"), out var doneSec) && doneSec > 0
                ? doneSec * 1000
                : 600_000;
            System.Text.Json.JsonElement res;
            try
            {
                var eval = page.EvaluateAsync<System.Text.Json.JsonElement>(SinglePassScript, new { sel = rowSelector, timeoutMs = doneTimeoutMs });
                // a dead .NET runtime never re-enables Run: stop as soon as the console says so. A remote session (BrowserStack)
                // also needs traffic while a long test runs: one pending evaluation is silence to it, and it closed a WebGL
                // session as idle ("Socket idle from a long time", 2026-12-14) under a test that takes minutes.
                var sinceKeepAlive = System.Diagnostics.Stopwatch.StartNew();
                // The page enforces doneTimeoutMs with its own timers, which never fire while its main thread is in a busy loop
                // (ML gate run 155 hung 63 min that way, Tuvok 2026-12-15): the host gives up 30 s after the page should have.
                var hostDeadline = System.Diagnostics.Stopwatch.StartNew();
                while (true)
                {
                    if (await Task.WhenAny(eval, Task.Delay(250)) == eval) { res = await eval; break; }
                    if (hostDeadline.ElapsedMilliseconds > (long)doneTimeoutMs + 30_000)
                    {
                        _ = eval.ContinueWith(t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);
                        Result = TestResult.Error;
                        PageRuntimeDead = true;
                        throw new TimeoutException($"The test did not finish within {doneTimeoutMs / 1000} s and the page stopped answering (its main thread never yields: a busy loop?); its page is replaced.");
                    }
                    if (sinceKeepAlive.Elapsed > TimeSpan.FromSeconds(20))
                    {
                        sinceKeepAlive.Restart();
                        try { await page.EvaluateAsync<int>("() => 1").WaitAsync(TimeSpan.FromSeconds(10)); } catch { }
                    }
                    bool died; lock (consoleErrors) died = consoleErrors.Any(IsRuntimeDeathMessage);
                    if (died)
                    {
                        Result = TestResult.Error;
                        PageRuntimeDead = true;
                        throw new Exception($"Test row shows no result - the page's .NET runtime is dead. Console: {consoleErrors.First(IsRuntimeDeathMessage)}");
                    }
                }
            }
            finally { page.Console -= OnConsole; }

            if (res.TryGetProperty("notReady", out _))
            {
                Result = TestResult.Error;
                PageRuntimeDead = true;
                throw new Exception("The test's Run button never became enabled (the page's .NET runtime is not responding).");
            }
            if (res.TryGetProperty("timeout", out _))
            {
                Result = TestResult.Error;
                PageRuntimeDead = true;
                throw new TimeoutException($"The test did not finish within {doneTimeoutMs / 1000} s; its page is replaced so it cannot keep running under the next test."
                    + (DeclaredTimeoutMs > doneTimeoutMs ? $" It declares {DeclaredTimeoutMs / 1000} s, above the harness cap: a finding, not a limit to raise." : ""));
            }
            string? Str(string name) => res.TryGetProperty(name, out var v) && v.ValueKind == System.Text.Json.JsonValueKind.String ? v.GetString() : null;
            bool Bool(string name) => res.TryGetProperty(name, out var v) && v.ValueKind == System.Text.Json.JsonValueKind.True;
            var stateMessage = Str("state");
            var cls = Str("cls") ?? "";
            string? blazorError = null;
            if (!Bool("had") && Bool("errVisible"))
            {
                var text = Str("errText");
                blazorError = string.IsNullOrWhiteSpace(text) ? "Blazor unhandled error (no message)" : text.Trim();
                PageRuntimeDead = true;
            }
            if (stateMessage == Str("stateBefore") && cls == (Str("classBefore") ?? ""))
            {
                Result = TestResult.Error;
                PageRuntimeDead = true;
                throw new Exception($"The test never ran: its row is unchanged after Run (the page's .NET runtime is not responding). {blazorError}");
            }
            var classes = cls.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            bool wasError = classes.Contains("test-error"), unsupported = classes.Contains("test-unsupported"), succeeded = classes.Contains("test-success");
            if (consoleErrors.Count > 0 || consoleWarnings.Count > 0)
            {
                Console.Error.WriteLine($"[{Name}] Console: {consoleErrors.Count} error(s), {consoleWarnings.Count} warning(s)");
                foreach (var err in consoleErrors) Console.Error.WriteLine($"  ERROR: {err}");
                foreach (var warn in consoleWarnings) Console.Error.WriteLine($"  WARN: {warn}");
            }
            ResultMessage = stateMessage;
            if (unsupported)
            {
                Result = TestResult.Unsupported;
                if (string.IsNullOrWhiteSpace(stateMessage)) stateMessage = "Skipped";
            }
            else if (wasError || blazorError != null)
            {
                Result = TestResult.Error;
                if (blazorError != null && !wasError) stateMessage = $"Blazor error during test: {blazorError}";
                else if (string.IsNullOrWhiteSpace(stateMessage)) stateMessage = "Failed";
                throw new Exception(stateMessage);
            }
            else if (!succeeded)
            {
                Result = TestResult.Error;
                PageRuntimeDead = true;
                var consoleHint = consoleErrors.Count > 0 ? $" Console: {consoleErrors[0]}" : "";
                throw new Exception($"Test row shows no result (not success, error or unsupported) - the test did not run or the page's .NET runtime is dead.{consoleHint}");
            }
            else
            {
                Result = TestResult.Success;
            }
        }
        catch (Exception ex)
        {
            throw new Exception($"Test {Name} failed with error: {ex.Message}");
        }
    }

    /// <summary>
    /// True for a console error that means the page's .NET runtime has exited (a Mono assertion or abort).
    /// </summary>
    private static bool IsRuntimeDeathMessage(string text) =>
        text.Contains("[MONO] * Assertion", StringComparison.Ordinal)
        || text.Contains(".NET runtime already exited", StringComparison.Ordinal)
        // mono: an unhandled exception ends the runtime (a StackOverflowException in shader generation, 2026-10-28)
        || text.Contains("FATAL UNHANDLED EXCEPTION", StringComparison.Ordinal);

    /// <summary>
    /// Checks if the Blazor error UI (#blazor-error-ui) is visible on the page.
    /// </summary>
    private static async Task<bool> IsBlazorErrorVisible(IPage page)
    {
        return await page.EvaluateAsync<bool>(
            "() => { var el = document.getElementById('blazor-error-ui'); return el != null && getComputedStyle(el).display !== 'none'; }");
    }

    /// <summary>
    /// Dismisses the Blazor error UI by reloading the page if it's visible.
    /// Returns the error text if one was found, null otherwise.
    /// </summary>
    private static async Task<string?> DismissBlazorErrorIfVisible(IPage page)
    {
        var visible = await IsBlazorErrorVisible(page);
        if (!visible) return null;
        var errorText = await page.EvaluateAsync<string>(
            "() => { var el = document.getElementById('blazor-error-ui'); return el ? el.innerText : ''; }");
        return string.IsNullOrWhiteSpace(errorText) ? "Blazor unhandled error (no message)" : errorText.Trim();
    }

    public async Task RunTest(IPage page)
    {
        try
        {
            var rowSelector = $"tr.{TestClassName}";

            // make sure we are on the test page this test is on
            if (page.Url != TestPageUrl)
            {
                await page.GotoAsync(TestPageUrl);

                // wait for test to load
                await page.WaitForSelectorAsync(rowSelector, new() { Timeout = 30000 });
            }

            // Check if Blazor error UI is already visible before this test
            var hadPreExistingBlazorError = await IsBlazorErrorVisible(page);

            // Capture console messages (errors + warnings) during the test
            var consoleErrors = new List<string>();
            var consoleWarnings = new List<string>();

            // ⚠️ WITHOUT THIS, A BROWSER TEST'S OWN Console.WriteLine IS THROWN AWAY. Only errors and
            // warnings were kept, so a benchmark or diagnostic line printed by a WebGPU/WebGL/Wasm test
            // appeared NOWHERE - the test passed and its numbers vanished, which reads as "the test
            // printed nothing" rather than "the harness dropped it". Hit 2026-09-15 by
            // BindGroupCost_WhereDoesCreateBindGroupGo, whose entire purpose is the line it prints.
            // Off by default because a full sweep's log volume is enormous.
            //   PMT_CONSOLE_LOG=<substring>   keep only matching lines
            //   PMT_CONSOLE_LOG=1 (or *)      keep everything, for one scoped run
            // Ported from SpawnDev.ILGPU.ML, which has had it since 2026-09-03.
            var logFilter = Environment.GetEnvironmentVariable("PMT_CONSOLE_LOG");
            var wantAllLogs = logFilter is "1" or "*";
            var captureLogs = !string.IsNullOrEmpty(logFilter);
            var consoleLogs = new List<string>();

            void OnConsole(object? sender, IConsoleMessage msg)
            {
                if (msg.Type == "error")
                    lock (consoleErrors) consoleErrors.Add(msg.Text);
                else if (msg.Type == "warning")
                    consoleWarnings.Add(msg.Text);
                else if (captureLogs && msg.Text != null
                         && (wantAllLogs || msg.Text.Contains(logFilter!, StringComparison.OrdinalIgnoreCase)))
                    consoleLogs.Add(msg.Text);
            }
            page.Console += OnConsole;

            // run the test
            var row = page.Locator(rowSelector);

            // find the button within THIS specific row
            var runButton = row.GetByRole(AriaRole.Button, new() { Name = "Run" });

            // wait for test button to be enabled
            await page.WaitForConditionAsync(async () =>
            {
                try { return await runButton.IsEnabledAsync(); }
                catch (TimeoutException) { return false; } // see the done-wait below
            });

            // The row before the run: a row unchanged afterwards never ran (a frozen page keeps its Run button enabled,
            // so the wait below returns at once). Ported from SpawnDev.Codecs (Geordi, 2026-10-28).
            var stateBefore = await row.Locator(".test-state").TextContentAsync();
            var classBefore = await row.GetAttributeAsync("class");

            // click the button to start the process for this row (button will be disabled)
            await runButton.ClickAsync();

            // wait for test to finish (button will become enabled again). A dead .NET runtime never re-enables it, so
            // stop as soon as the console says the runtime died instead of waiting out the 10-minute timeout.
            var runtimeDied = false;
            // A flat 600 s, not raised for a test that declares more (see DeclaredTimeoutMs). PMT_BROWSER_DONE_TIMEOUT_SEC: an
            // explicit limit for one deliberate run (checking the overrun path below with a short one, or MEASURING how long
            // something really takes), never to make a sweep green.
            var doneTimeoutMs = int.TryParse(Environment.GetEnvironmentVariable("PMT_BROWSER_DONE_TIMEOUT_SEC"), out var doneSec) && doneSec > 0
                ? doneSec * 1000
                : 600_000;
            try
            {
                await page.WaitForConditionAsync(async () =>
                {
                    lock (consoleErrors) runtimeDied = consoleErrors.Any(IsRuntimeDeathMessage);
                    if (runtimeDied) return true;
                    // Playwright's own 30 s limit on one state check: it waits for the page to render, which a long D3D shader
                    // compile in Chrome's GPU process holds up. That is "not finished yet" (doneTimeoutMs still bounds the wait);
                    // it was reported as "did not finish within 600 s" 31 s into a test that had just passed (2026-12-15).
                    try { return await runButton.IsEnabledAsync(); }
                    catch (TimeoutException) { return false; }
                }, doneTimeoutMs);
            }
            catch (TimeoutException)
            {
                // The test is STILL RUNNING in the page. Without a new page the next test would start beside it, and the
                // overrun test could change shared state under it (ML 2026-11-23: a test held up by a model download
                // restored a static setting in the middle of the next test). Recycling the page closes it, which ends the
                // overrun test; the lane loop does that when PageRuntimeDead is set.
                page.Console -= OnConsole;
                Result = TestResult.Error;
                PageRuntimeDead = true;
                throw new TimeoutException($"The test did not finish within {doneTimeoutMs / 1000} s; its page is replaced so it cannot keep running under the next test."
                    + (DeclaredTimeoutMs > doneTimeoutMs ? $" It declares {DeclaredTimeoutMs / 1000} s, above the harness cap: a finding, not a limit to raise." : ""));
            }

            // Stop capturing console
            page.Console -= OnConsole;

            // Only flag a Blazor error if it appeared NEW during this test (wasn't already there)
            string? blazorError = null;
            if (!hadPreExistingBlazorError)
                blazorError = await DismissBlazorErrorIfVisible(page);

            // After a Blazor unhandled error the app is in an unknown state, and a fatal one (a StackOverflowException in
            // the page) leaves the DOM frozen, so the next test gets a fresh page.
            if (blazorError != null)
                PageRuntimeDead = true;

            // current state text
            var stateMessage = await row.Locator(".test-state").TextContentAsync();
            if (stateMessage == stateBefore && await row.GetAttributeAsync("class") == classBefore)
            {
                Result = TestResult.Error;
                PageRuntimeDead = true;
                throw new Exception($"The test never ran: its row is unchanged after Run (the page's .NET runtime is not responding). {blazorError}");
            }

            //  check for error  class
            var wasError = await row.EvaluateAsync<bool>("el => el.classList.contains('test-error')");

            //  check for error  class
            var unsupported = await row.EvaluateAsync<bool>("el => el.classList.contains('test-unsupported')");

            // A pass needs POSITIVE evidence. When the .NET runtime in the page dies (a Mono assertion under AOT,
            // 2026-10-13), Run clicks do nothing and the row never gets a result class - this used to be read as
            // Success, so every later test on the page "passed" without running.
            var succeeded = await row.EvaluateAsync<bool>("el => el.classList.contains('test-success')");

            // Log console errors/warnings/matched logs to stderr for diagnostics
            if (consoleErrors.Count > 0 || consoleWarnings.Count > 0 || consoleLogs.Count > 0)
            {
                Console.Error.WriteLine($"[{Name}] Console: {consoleErrors.Count} error(s), {consoleWarnings.Count} warning(s)"
                                        + (consoleLogs.Count > 0 ? $", {consoleLogs.Count} matched log(s)" : ""));
                foreach (var err in consoleErrors)
                    Console.Error.WriteLine($"  ERROR: {err}");
                foreach (var warn in consoleWarnings)
                    Console.Error.WriteLine($"  WARN: {warn}");
                foreach (var log in consoleLogs)
                    Console.Error.WriteLine($"  LOG: {log}");
            }

            ResultMessage = stateMessage;

            if (unsupported)
            {
                Result = TestResult.Unsupported;
                if (string.IsNullOrWhiteSpace(stateMessage))
                {
                    stateMessage = "Skipped";
                }
            }
            else if (wasError || blazorError != null)
            {
                Result = TestResult.Error;
                if (blazorError != null && !wasError)
                {
                    // Test reported success but Blazor framework threw an unhandled error
                    stateMessage = $"Blazor error during test: {blazorError}";
                }
                else if (string.IsNullOrWhiteSpace(stateMessage))
                {
                    stateMessage = "Failed";
                }
                throw new Exception(stateMessage);
            }
            else if (!succeeded || runtimeDied)
            {
                Result = TestResult.Error;
                PageRuntimeDead = true;
                var consoleHint = consoleErrors.Count > 0 ? $" Console: {consoleErrors[0]}" : "";
                throw new Exception($"Test row shows no result (not success, error or unsupported) - the test did not run or the page's .NET runtime is dead.{consoleHint}");
            }
            else
            {
                Result = TestResult.Success;
                if (string.IsNullOrWhiteSpace(stateMessage))
                {
                    stateMessage = "Success";
                }
            }
        }
        catch (Exception ex)
        {
            throw new Exception($"Test {Name} failed with error: {ex.Message}");
        }
    }
}
