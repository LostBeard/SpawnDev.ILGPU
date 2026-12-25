using Microsoft.Playwright;
using SpawnDev.UnitTesting;
using System.Diagnostics;
using System.Text.Json;

namespace PlaywrightMultiTest
{
    public class ProjectRunner
    {
        public static ProjectRunner Instance => GetRunner().GetAwaiter().GetResult()!;
        private static Task<ProjectRunner>? _projectRunner;
        public List<TestableProject> TestableProjects { get; } = new List<TestableProject>();

        /// <summary>
        /// Returns an initialized ProjectRunner singleton
        /// </summary>
        /// <returns></returns>
        static Task<ProjectRunner> GetRunner() => _projectRunner ??= new Func<Task<ProjectRunner>>(async () =>
        {
            var ret = new ProjectRunner();
            await ret.Init().ConfigureAwait(false);
            return ret;
        })();

        /// <summary>
        /// Private consturoctor to prevent external instantiation. The runner should only be created through the GetRunner property which ensures proper initialization.
        /// </summary>
        private ProjectRunner() { }

        /// <summary>
        /// Chromium launch args. When PMT_DAWN_DUMP=1, also enable Dawn's dump_shaders toggle so
        /// Chrome's WGSL compiler (Tint) emits the translated backend shader (HLSL on D3D12 / SPIR-V
        /// on Vulkan) AND the input WGSL to the Chrome log; disable_symbol_renaming keeps our v_NNN
        /// names so the dump is greppable. The log is written to a file via --log-file so we can read
        /// Tint's actual output and see where it diverges from the WGSL we emit (e.g. the bf16 radix
        /// ordering-transform miscompile). Off by default — debug-only, no effect on normal runs.
        /// </summary>
        private static string[] BuildChromiumArgs()
        {
            var args = new System.Collections.Generic.List<string>
            {
                "--enable-unsafe-webgpu",
                // NO "Vulkan" here: forcing Chromium's Vulkan feature on Windows pushed Dawn off its
                // native D3D12 path and the browser silently fell back to the SwiftShader SOFTWARE
                // WebGPU adapter (vendor=google arch=swiftshader isFallbackAdapter=true - caught by
                // the ML repo's WebGPU_AdapterIdentity_Probe 2026-07-03, confirmed here by Captain).
                // Every WebGPU perf number measured before this fix was CPU-software-rasterizer time.
                "--enable-features=WebGPUService,SkiaGraphite,FileSystemAccessPersistentPermission",
                "--ignore-gpu-blocklist",
                // Fail loudly rather than silently falling back to SwiftShader again.
                "--disable-software-rasterizer",
                // Unquantized GPU timestamps for 'timestamp-query' (Chrome otherwise rounds to
                // 100us, which zeroes most per-pass durations in kernel attribution).
                "--enable-webgpu-developer-features",
                "--no-sandbox",
                "--disable-features=FileSystemAccessPermissionPrompt",
                "--allow-file-access-from-files"
            };
            // PMT_SOFTWARE_GL=1: the browser a user without a usable GPU has. No GPU process, WebGL on SwiftShader (its
            // MAX_TEXTURE_SIZE is 8192, the 16384-wide buffer textures broke on it: Lore, SpawnGen SD-Turbo, 2026-11-20),
            // no WebGPU adapter. Only for tests aimed at that path (PMT_FILTER=WebGLTests...); off by default.
            if (Environment.GetEnvironmentVariable("PMT_SOFTWARE_GL") == "1")
            {
                args.Remove("--disable-software-rasterizer");
                args.Add("--disable-gpu");
                args.Add("--enable-unsafe-swiftshader");
                LogStatus("[PMT_SOFTWARE_GL] browser without GPU: --disable-gpu, WebGL on SwiftShader");
            }
            // PMT_SOFTWARE_GL=d3d11: WebGL through ANGLE's Direct3D 11 path as on every Windows PC, on Windows' software
            // renderer (WARP). SwiftShader never meets D3D's shader compiler (FXC), so what FXC makes of a shader showed only
            // on a PC with a graphics card (a double lost its low half beside the logarithm helpers, gate of 5.4.99, 2026-12-25).
            else if (Environment.GetEnvironmentVariable("PMT_SOFTWARE_GL") == "d3d11")
            {
                args.Add("--use-angle=d3d11-warp");
                LogStatus("[PMT_SOFTWARE_GL] WebGL through Direct3D 11 on WARP: --use-angle=d3d11-warp");
            }
            // Expose a TCP CDP endpoint so a run can be inspected WHILE it executes (live JS eval:
            // interop slot-table census, heap stats, console capture, screenshots).
            //
            // Playwright drives this browser over --remote-debugging-pipe (inherited stdio handles
            // owned by the testhost). A pipe admits exactly ONE client and cannot be joined, and Chrome
            // cannot have the port enabled after launch - so WITHOUT this flag an in-flight PMT run is
            // completely opaque to external tooling, and diagnosing a leak means throwing the run away
            // and re-running under a hand-rolled browser (which then is NOT what PMT actually tests).
            // Adding the port is additive: Playwright keeps using its pipe either way.
            //
            // PMT_CDP_PORT=off (or 0) disables. Default 9223 - deliberately NOT 9222, so this never
            // collides with a hand-launched debug Chrome on the standard port.
            var cdpPort = Environment.GetEnvironmentVariable("PMT_CDP_PORT");
            if (!string.Equals(cdpPort, "off", StringComparison.OrdinalIgnoreCase) && cdpPort != "0")
            {
                var port = int.TryParse(cdpPort, out var p) ? p : 9223;
                args.Add($"--remote-debugging-port={port}");
                LogStatus($"[PMT_CDP] DevTools endpoint on http://127.0.0.1:{port} (PMT_CDP_PORT=off to disable)");
            }
            // PMT_DAWN_FEATURES=<toggle>[,<toggle>...] enables Dawn toggles for the run (e.g. use_dxc,
            // to compare the D3D12 shader compilers). Chrome honours only ONE --enable-dawn-features
            // switch, so these merge with PMT_DAWN_DUMP's toggles.
            var dawnFeatures = new System.Collections.Generic.List<string>();
            var extraDawn = Environment.GetEnvironmentVariable("PMT_DAWN_FEATURES");
            if (!string.IsNullOrWhiteSpace(extraDawn))
            {
                dawnFeatures.AddRange(extraDawn.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
                LogStatus($"[PMT_DAWN_FEATURES] {extraDawn}");
            }
            if (Environment.GetEnvironmentVariable("PMT_DAWN_DUMP") == "1")
            {
                var logFile = Environment.GetEnvironmentVariable("PMT_DAWN_LOG")
                    ?? Path.Combine(Path.GetTempPath(), "chrome_dawn_dump.log");
                try { if (File.Exists(logFile)) File.Delete(logFile); } catch { }
                dawnFeatures.Add("dump_shaders");
                dawnFeatures.Add("disable_symbol_renaming");
                args.Add("--enable-logging");
                args.Add($"--log-file={logFile}");
                args.Add("--v=1");
                LogStatus($"[PMT_DAWN_DUMP] Tint shader dump ON -> {logFile}");
            }
            if (dawnFeatures.Count > 0)
                args.Add($"--enable-dawn-features={string.Join(",", dawnFeatures)}");
            // PMT_DAWN_DISABLE=<toggle>[,...] switches Dawn toggles off: use_dxc makes D3D12 compile with FXC, as on a GPU without
            // shader model 6.
            var disabledDawn = Environment.GetEnvironmentVariable("PMT_DAWN_DISABLE");
            if (!string.IsNullOrWhiteSpace(disabledDawn))
            {
                args.Add($"--disable-dawn-features={disabledDawn}");
                LogStatus($"[PMT_DAWN_DISABLE] {disabledDawn}");
            }
            return args.ToArray();
        }

        /// <summary>
        /// Runs dotnet and waits for it. A run is killed when it has printed NOTHING for <c>PMT_DOTNET_IDLE_SECONDS</c> (default 600: hung),
        /// or past <paramref name="maxSeconds"/> in all (default <c>PMT_DOTNET_MAX_SECONDS</c>, else 3600). It used to be killed after a flat
        /// 300 s, which killed healthy work: a cold first publish of a demo in a fresh clone (restoring every package) runs past 300 s while
        /// still progressing, and PMT then refused the whole sweep with "NO BROWSER PAGE" (Lore on an ML clone, 2026-11-18; the second
        /// publish took 35 s; Tuvok's fix in ML 4ad4125c, ported here). <paramref name="quietAllowed"/> turns the idle kill off (only the
        /// overall limit applies) for an AOT publish, whose native compile can print nothing for longer than the idle limit.
        /// </summary>
        private static async Task<int> RunDotnetAsync(string args, string workingDir, int maxSeconds = 0, bool quietAllowed = false)
        {
            if (maxSeconds <= 0)
                maxSeconds = int.TryParse(Environment.GetEnvironmentVariable("PMT_DOTNET_MAX_SECONDS"), out var mx) && mx > 0 ? mx : 3600;
            int idleSeconds = int.TryParse(Environment.GetEnvironmentVariable("PMT_DOTNET_IDLE_SECONDS"), out var idl) && idl > 0 ? idl : 600;
            if (quietAllowed)
                idleSeconds = maxSeconds;
            LogStatus($"RunDotnetAsync: dotnet {args.Split(' ')[0]} (killed after {idleSeconds}s without output or {maxSeconds}s in all)");
            var startInfo = new ProcessStartInfo("dotnet", args)
            {
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
            };
            using var p = new Process();
            p.StartInfo = startInfo;
            p.EnableRaisingEvents = true;

            // Use event-based async reads to avoid pipe buffer deadlocks; every line resets the idle clock.
            long lastOutputTicks = Environment.TickCount64;
            var errors = new System.Collections.Concurrent.ConcurrentQueue<string>();
            void OnLine(string? text)
            {
                if (text == null) return;
                Interlocked.Exchange(ref lastOutputTicks, Environment.TickCount64);
                if (text.Contains("error", StringComparison.OrdinalIgnoreCase) && !text.Contains(" 0 Error") && errors.Count < 20 && !errors.Contains(text.Trim())) errors.Enqueue(text.Trim());
            }
            p.OutputDataReceived += (_, e) => OnLine(e.Data);
            p.ErrorDataReceived += (_, e) => OnLine(e.Data);

            var exitTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            p.Exited += (_, _) => exitTcs.TrySetResult(true);

            p.Start();
            LogStatus($"RunDotnetAsync: started PID={p.Id}");
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();

            // Wait for exit, a silence of idleSeconds (hung) or maxSeconds in all
            long startTicks = Environment.TickCount64;
            string? killReason = null;
            bool exited = false;
            while (!exited)
            {
                var done = await Task.WhenAny(exitTcs.Task, Task.Delay(1000)).ConfigureAwait(false);
                if (done == exitTcs.Task) { exited = true; break; }
                long now = Environment.TickCount64;
                long idleMs = now - Interlocked.Read(ref lastOutputTicks);
                if (idleMs >= idleSeconds * 1000L) killReason = $"no output for {idleMs / 1000}s";
                else if (now - startTicks >= maxSeconds * 1000L) killReason = $"{(now - startTicks) / 1000}s in all";
                if (killReason != null) break;
            }

            if (exited)
            {
                // WaitForExit() with no args can hang if child processes still hold
                // redirected stream handles. Use a short timed wait instead.
                p.WaitForExit(5000);
                LogStatus($"RunDotnetAsync: done PID={p.Id} exit={p.ExitCode}");
                // Without them a failed publish was only "exit=1"
                if (p.ExitCode != 0)
                    foreach (var error in errors) LogStatus($"  {error}");
                return p.ExitCode;
            }
            else
            {
                LogStatus($"RunDotnetAsync: TIMEOUT ({killReason}), killing PID={p.Id}...");
                Console.WriteLine($"[PMT] dotnet {args.Split(' ')[0]} killed: {killReason} (PMT_DOTNET_IDLE_SECONDS / PMT_DOTNET_MAX_SECONDS / PMT_PUBLISH_TIMEOUT_SEC)");
                try { p.Kill(entireProcessTree: true); } catch { }
                return -1;
            }
        }
        /// <summary>
        /// Async initialization method for the ProjectRunner. This is where you can perform any setup that needs to happen before tests are enumerated, such as reading configuration files, setting up logging, etc.
        /// </summary>
        /// <returns></returns>
        // Status file for diagnosing startup hangs
        private static readonly string StatusFile = Path.Combine(
            AppContext.BaseDirectory, "..", "..", "..", "init_status.log");
        internal static void LogStatus(string msg)
        {
            var tid = Environment.CurrentManagedThreadId;
            var isPool = Thread.CurrentThread.IsThreadPoolThread;
            var line = $"[{DateTime.Now:HH:mm:ss.fff}] [T{tid}{(isPool ? ",pool" : "")}] {msg}";
            Console.Error.WriteLine($"[PlaywrightMultiTest] {msg}");
            try { File.AppendAllText(StatusFile, line + "\n"); } catch { }
        }

        private async Task Init()
        {
            try { File.WriteAllText(StatusFile, ""); } catch { } // clear
            LogStatus("Init() started");

            string[] args = Environment.GetCommandLineArgs();
            // Support both --filter=VALUE and --filter VALUE formats
            var filter = args.LastOrDefault(o => o.StartsWith("--filter="))?.Substring(9);
            if (filter == null)
            {
                for (int i = 0; i < args.Length - 1; i++)
                {
                    if (args[i] == "--filter")
                    {
                        filter = args[i + 1];
                        break;
                    }
                }
            }
            // `dotnet test --filter` is consumed by the NUnit adapter, NOT passed to this
            // testhost as a process arg — so PMT enumerates the FULL set and NUnit selects
            // cases afterwards. That was fine when RunTest executed per case, but the parallel
            // scheduler runs the enumerated set up-front in StartUp, so an unscoped enumeration
            // would run everything. PMT_FILTER (substring match, this testhost CAN read it) lets
            // dev runs scope the scheduled set: e.g. `PMT_FILTER=VectorAddTest dotnet test ...`.
            filter ??= Environment.GetEnvironmentVariable("PMT_FILTER");
            if (string.IsNullOrWhiteSpace(filter)) filter = null;   // PMT_FILTER set to nothing (a CI job, a shell) means every test; "" matched none
            if (!string.IsNullOrEmpty(filter)) LogStatus($"Test filter active: '{filter}' (substring match)");

            // Backend scoping, independent of the name filter - see LaneFilter().
            var laneFilter = LaneFilter();
            if (laneFilter != null)
                LogStatus($"PMT_LANES active: only [{string.Join(", ", laneFilter)}] lanes are scheduled.");


            LogStatus("Discovering projects...");
            var projects = ProjectDiscovery.GetWorkspaceRoot();
            LogStatus($"Found {projects.Count()} projects");
            // add tests to _tests list based on the projects found. You can use the ProjectDetails to determine what kind of project it is and how to get the tests from it. For example, if it's a Blazor WASM project, you might want to start a Playwright instance and navigate to the app to get the tests. If it's a console app, you might want to run the exe with a specific argument to get the tests.
            foreach (var project in projects)
            {
                if (IsLeftOut(laneFilter, project.AppProjectType))
                {
                    LogStatus($"{project.Name} is left out: PMT_LANES names none of its lanes.");
                    continue;
                }
                if (project.AppProjectType == ProjectType.BlazorWasm)
                {
                    var testableProject = new TestableBlazorWasm
                    {
                        ProjectDetails = project,
                    };
                    TestableProjects.Add(testableProject);

                    var buildTest = new ProjectTest(testableProject, $"Build {project.Name}");
                    testableProject.Tests.Add(buildTest);

                    var indexPath = Path.Combine(testableProject.ProjectDetails.WwwRoot, "index.html");

                    // build a publish version of the app for testing.
                    // -p:BuildInParallel=false + -maxcpucount:1 keep the publish single-threaded so
                    // MSBuild worker nodes do not crash with MSB4166 ("Child node exited prematurely")
                    // when other crew (Riker / Tuvok) are running their own PMT sweeps in parallel.
                    // PMT_PUBLISH_ARGS: extra publish arguments for this sweep. The AOT lane is
                    //   PMT_PUBLISH_ARGS="-p:RunAOTCompilation=true -p:WasmStripILAfterAOT=false -p:WasmDedup=false"
                    // (ILGPU compiles kernels from the KEPT IL; WasmDedup=false compiles the generic instances per assembly in
                    // parallel - minutes, not an hour). Found the RadixSortPairs AOT crash class of bug (2026-10-02).
                    var extraPublishArgs = Environment.GetEnvironmentVariable("PMT_PUBLISH_ARGS");
                    // An AOT publish of the Demo takes ~9 min here even with WasmDedup=false (105 assemblies, and the
                    // re-publish is not incremental), so the old flat 5 min limit killed it (2026-10-13). Every publish is now
                    // killed only when silent for PMT_DOTNET_IDLE_SECONDS or past its overall limit (RunDotnetAsync); an AOT
                    // publish skips the idle kill (its native compile can be silent for long stretches). PMT_PUBLISH_TIMEOUT_SEC
                    // still sets the overall limit of a publish.
                    var isAotPublish = extraPublishArgs?.Contains("RunAOTCompilation=true", StringComparison.OrdinalIgnoreCase) == true;
                    var publishMaxSeconds = int.TryParse(Environment.GetEnvironmentVariable("PMT_PUBLISH_TIMEOUT_SEC"), out var publishTimeoutSec) && publishTimeoutSec > 0
                        ? publishTimeoutSec
                        : 0;
                    // Each publish writes fingerprinted _framework files (and their .br / .gz) under new names and never removes the
                    // old ones: the ILGPU Demo's publish folder had grown to 6.9 GB / 4418 .wasm files, and Codecs' to 62 GB, which
                    // filled D: (Geordi, 2026-12-15). Start every publish from an empty folder.
                    try { if (Directory.Exists(project.PublishPath)) Directory.Delete(project.PublishPath, recursive: true); }
                    catch (Exception ex) { LogStatus($"Could not clear {project.PublishPath} before publishing: {ex.Message}"); }
                    LogStatus($"Publishing {project.Name}...{(string.IsNullOrWhiteSpace(extraPublishArgs) ? "" : $" [PMT_PUBLISH_ARGS {extraPublishArgs}]")}");
                    var pubResult = await RunDotnetAsync($"publish \"{project.CsprojPath}\" -c Release -p:BuildInParallel=false -maxcpucount:1 {extraPublishArgs}", project.Directory, publishMaxSeconds, quietAllowed: isAotPublish).ConfigureAwait(false);
                    LogStatus($"Publish {project.Name}: exit={pubResult}");
                    if (pubResult != 0 || !File.Exists(indexPath))
                    {
                        // build failed
                        buildTest.SetError();
                        continue;
                    }

                    try
                    {
                        LogStatus("Installing Playwright browsers...");
                        var exitCode = Microsoft.Playwright.Program.Main(new[] { "install" });

                        if (exitCode != 0)
                        {
                            throw new Exception($"Playwright browser installation failed with exit code {exitCode}");
                        }

                        // start a static file server to serve the published output
                        // Fixed port so IndexedDB persists across runs (same origin = same IDB)
                        var _port = 5451;
                        var baseUrl = $"https://localhost:{_port}/";
                        testableProject.Server = new StaticFileServer(testableProject.ProjectDetails.WwwRoot, baseUrl);
                        // start https server to serve the Blazor WASM app
                        testableProject.Server.Start();

                        // create a playwright browser, navigate to the app, and enumerate the tests
                        LogStatus("Creating Playwright instance...");
                        testableProject.Playwright = await Playwright.CreateAsync().ConfigureAwait(false);
                        // launch browser
                        // Use persistent context so IndexedDB, localStorage, and
                        // File System Access permissions survive across test runs.
                        // This enables ShaderDebugService's debug folder persistence.
                        var userDataDir = Path.Combine(Path.GetTempPath(), "SpawnDev.ILGPU.PlaywrightProfile");
                        Directory.CreateDirectory(userDataDir);
                        // The profile's HTTP cache goes before every run. A corrupt entry in it made a boot file fail with
                        // net::ERR_CACHE_READ_FAILURE; the .NET loader fetches boot files with cache "force-cache" and does not
                        // retry, so the test page never started (2026-11-05, 2026-11-10, 2026-11-24 when TJ saw the page stall,
                        // 2026-11-25 with the evidence in WGSLDumps/init_failure_*). A run publishes fresh files anyway, so the
                        // cache holds nothing it needs; WebGPU's shader caches and the site storage are left alone.
                        foreach (var cacheDir in new[] { "Cache", "Code Cache" })
                        {
                            var path = Path.Combine(userDataDir, "Default", cacheDir);
                            try { if (Directory.Exists(path)) Directory.Delete(path, true); }
                            catch (Exception ex) { LogStatus($"Could not clear the profile's {cacheDir} ({ex.Message}); a corrupt entry there can stop the test page from starting"); }
                        }
                        if (BrowserStackRemote.Enabled)
                        {
                            // PMT_REMOTE=browserstack: a BrowserStack browser (Apple Metal etc.) through the Local tunnel
                            (testableProject.Browser, testableProject.BrowserContext) =
                                await BrowserStackRemote.ConnectAsync(testableProject.Playwright, LogStatus).ConfigureAwait(false);
                        }
                        else
                        {
                        LogStatus($"Launching Chromium (persistent profile: {userDataDir})...");
                        testableProject.BrowserContext = await testableProject.Playwright.Chromium.LaunchPersistentContextAsync(
                            userDataDir,
                            new BrowserTypeLaunchPersistentContextOptions
                            {
                                Headless = false,
                                // Installed Chrome by DEFAULT, not Playwright's bundled Chromium: the
                                // bundled build only ever exposes the SwiftShader SOFTWARE WebGPU
                                // adapter on this machine (vendor=google arch=swiftshader
                                // isFallbackAdapter=true; fresh profile + ignore-blocklist made no
                                // difference) - every WebGPU perf number before 2026-07-03 was
                                // CPU-rasterizer time. Real Chrome exposes the hardware adapter (and is
                                // what users run anyway). PMT_BROWSER_CHANNEL still overrides (set it
                                // to "bundled" to deliberately run the bundled Chromium, e.g. as a
                                // V8-version discriminator for engine-level wasm issues).
                                Channel = Environment.GetEnvironmentVariable("PMT_BROWSER_CHANNEL") switch
                                {
                                    "bundled" => null,
                                    string s => s,
                                    null => "chrome",
                                },
                                Args = BuildChromiumArgs(),
                                // the static server's certificate is trusted only where somebody installed it, and in a fresh clone it is made for the run
                                IgnoreHTTPSErrors = true
                            }).ConfigureAwait(false);
                        testableProject.Browser = testableProject.BrowserContext.Browser;
                        }
                        // Grant all available permissions to avoid prompts
                        try
                        {
                            await testableProject.BrowserContext.GrantPermissionsAsync(
                                new[] { "clipboard-read", "clipboard-write" }).ConfigureAwait(false);
                        }
                        catch (Exception ex) when (BrowserStackRemote.Enabled) { LogStatus($"BrowserStack: clipboard permissions not granted ({ex.Message})"); }
                        // Temporary: capture browser console output containing WGSL dumps to a log file
                        var wgslDumpDir = Path.Combine(project.Directory, "..", "PlaywrightMultiTest", "WGSLDumps");
                        Directory.CreateDirectory(wgslDumpDir);
                        var consoleLogPath = Path.Combine(wgslDumpDir, "browser_console.log");
                        File.WriteAllText(consoleLogPath, ""); // clear previous log
                        var wasmDumpChunks = new System.Collections.Generic.List<string>();

                        void HookPageConsole(Microsoft.Playwright.IPage page, string label)
                        {
                            void LogNetwork(string line)
                            {
                                try { lock (wasmDumpChunks) File.AppendAllText(consoleLogPath, $"[{label}][network] {line}\n---END_MSG---\n"); } catch { }
                            }
                            page.RequestFailed += (_, req) => LogNetwork($"FAILED {req.Url}: {req.Failure}");
                            page.Response += (_, resp) => { if (resp.Status >= 400) LogNetwork($"HTTP {resp.Status} {resp.Url}"); };
                            page.PageError += (_, error) => LogNetwork($"PAGE ERROR {error}");
                            // A renderer that dies (out of memory, a renderer fault) logs nothing to the console; without this a
                            // "page runtime dead" test left no trace of why (MaxBufferLength Wasm at-limit, 2026-12-07).
                            page.Crash += (_, _) =>
                            {
                                LogNetwork("PAGE CRASHED: the renderer process is gone (out of memory or a renderer fault)");
                                LogStatus($"PAGE CRASHED ({label}): the renderer process is gone (out of memory or a renderer fault)");
                            };
                            page.Console += (_, msg) =>
                            {
                                var text = msg.Text;
                                // Capture Wasm binary dumps: collect base64 chunks and write to disk
                                if (text.StartsWith("[Wasm_DUMP]"))
                                {
                                    wasmDumpChunks.Add(text.Substring("[Wasm_DUMP]".Length));
                                }
                                else if (text.StartsWith("[Wasm_DUMP_END]") && wasmDumpChunks.Count > 0)
                                {
                                    try
                                    {
                                        var b64 = string.Join("", wasmDumpChunks);
                                        var bytes = Convert.FromBase64String(b64);
                                        var wasmPath = Path.Combine(wgslDumpDir, $"wasm_dump_{DateTime.Now:HHmmss}.wasm");
                                        File.WriteAllBytes(wasmPath, bytes);
                                        LogStatus($"Wasm binary dumped: {wasmPath} ({bytes.Length} bytes)");
                                    }
                                    catch (Exception ex) { LogStatus($"Wasm dump failed: {ex.Message}"); }
                                    wasmDumpChunks.Clear();
                                }
                                else if (text.StartsWith("[Wasm_DUMP_START]"))
                                {
                                    wasmDumpChunks.Clear();
                                }
                                // Log WGSL/Wasm traces, errors, and P2P-layer diagnostic lines so
                                // multi-popup WebRTC flows (P2P two-tab test) leave a trail for
                                // offline diagnosis.
                                if (text.Contains("WGSL") || text.Contains("@compute") || text.Contains("@workgroup_size") || text.Contains("WGSL_DUMP") || text.Contains("GLSL_DUMP") || text.Contains("[WasmWorker]") || text.Contains("[Wasm") || text.Contains("-Mode] PMT_") || text.Contains("[report]") || text.Contains("CONV2D_TRACE") || text.Contains("TEX_UNIT") || text.Contains("PREPROCESS_TRACE") || text.Contains("LAYER_TRACE") || text.Contains("LOGITS_TRACE") || text.Contains("CPU_LOGITS") || text.Contains("DISP_TRACE") || text.Contains("TF_OFFSET") || text.Contains("[Peer]") || text.Contains("[RtcPeer]") || text.Contains("[sd_compute]") || text.Contains("[P2PCompute") || text.Contains("[P2P ") || text.Contains("[Torrent") || msg.Type == "error" || ConsoleAll)
                                {
                                    try
                                    {
                                        File.AppendAllText(consoleLogPath, $"[{label}][{msg.Type}] {text}\n---END_MSG---\n");
                                    }
                                    catch { }
                                }
                            };
                        }

                        // Hook console on any popup/new page created by window.open so tests that
                        // drive multi-window flows (P2P two-popup test) capture diagnostics from
                        // every popup, not just the test-driver page.
                        testableProject.BrowserContext.Page += (_, newPage) =>
                        {
                            try { HookPageConsole(newPage, newPage.Url); } catch { }
                        };

                        // PMT_INIT_SCRIPT: a JS file every page of this context runs before its own scripts (recycled pages
                        // too), e.g. a WebGPU call recorder for a driver-bug reproduction.
                        var initScript = Environment.GetEnvironmentVariable("PMT_INIT_SCRIPT");
                        if (!string.IsNullOrEmpty(initScript))
                        {
                            await testableProject.BrowserContext.AddInitScriptAsync(scriptPath: initScript).ConfigureAwait(false);
                            LogStatus($"[PMT_INIT_SCRIPT] {initScript}");
                        }

                        // new page
                        testableProject.Page = await testableProject.BrowserContext.NewPageAsync().ConfigureAwait(false);
                        HookPageConsole(testableProject.Page, "main");

                        // go to the app's unit tests page.
                        var testPageUrl = new Uri(new Uri(baseUrl), testableProject.TestPage).ToString();
                        // Stage-3d dual-mode CI: PMT_WASM_SIMD=off appends ?wasmsimd=off so the app forces
                        // the Wasm SCALAR path for the whole sweep (scalar-mode cross-mode oracle on SIMD HW).
                        if (string.Equals(Environment.GetEnvironmentVariable("PMT_WASM_SIMD"), "off", StringComparison.OrdinalIgnoreCase))
                        {
                            testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "wasmsimd=off";
                            LogStatus("PMT_WASM_SIMD=off -> forcing scalar Wasm path for this sweep");
                        }
                        // PMT_WASM_SCF=off appends ?wasmscf=off: the Wasm backend keeps the br_table state machine for every
                        // function (WasmBackend.StructuredControlFlow = false), the A/B of WasmStructuredControlFlow.cs.
                        if (string.Equals(Environment.GetEnvironmentVariable("PMT_WASM_SCF"), "off", StringComparison.OrdinalIgnoreCase))
                        {
                            testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "wasmscf=off";
                            LogStatus("PMT_WASM_SCF=off -> Wasm structured control flow off for this sweep");
                        }
                        // PMT_WASM_HOMES=off appends ?wasmhomes=off: WasmAccelerator.KeepBuffersResident = false, the lane with buffer homes off
                        if (string.Equals(Environment.GetEnvironmentVariable("PMT_WASM_HOMES"), "off", StringComparison.OrdinalIgnoreCase))
                        {
                            testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "wasmhomes=off";
                            LogStatus("PMT_WASM_HOMES=off -> Wasm buffer homes off for this sweep");
                        }
                        // PMT_WEBGPU_VERIFY=on appends ?webgpuverify=on: WebGPUBackend.VerifyScalarPacking, every launch of every test checks its
                        // packed scalars and its argument layout against the reference code. Run the WebGPU lane with it after touching either.
                        if (string.Equals(Environment.GetEnvironmentVariable("PMT_WEBGPU_VERIFY"), "on", StringComparison.OrdinalIgnoreCase))
                        {
                            testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "webgpuverify=on";
                            LogStatus("PMT_WEBGPU_VERIFY=on -> WebGPU scalar packing and argument layouts verified at every launch");
                        }
                        LogStatus($"Navigating to {testPageUrl}...");
                        await testableProject.Page.GotoAsync(testPageUrl).ConfigureAwait(false);
                        LogStatus("Page loaded, waiting for test table...");

                        // wait for tests to load
                        await testableProject.Page.WaitForSelectorAsync("table.unit-test-ready", new() { Timeout = 30000 }).ConfigureAwait(false);
                        LogStatus("Test table ready");

                        // Enumerate test rows via a single browser-side JS evaluation
                        // instead of one-IPC-per-row. With ~5000+ rows on the multi-
                        // backend ILGPU matrix the per-row round-trip pattern was
                        // burning multiple minutes of dead time after the page rendered
                        // but before the first test ran. Cribbed from Tuvok's
                        // tuvok-to-team-pmt-enumeration-speedup-2026-04-25.md (Codecs
                        // commit f16b27b). Same semantics, ~7000x fewer IPC calls.
                        var rowsJson = await testableProject.Page.EvaluateAsync<System.Text.Json.JsonElement>(@"() => {
                            const rows = document.querySelectorAll('table.unit-test-view tbody tr');
                            return Array.from(rows).map(r => ({
                                typeName: r.querySelector('.test-type-name')?.textContent ?? '',
                                methodName: r.querySelector('.test-method-name')?.textContent ?? '',
                                timeoutMs: parseInt(r.getAttribute('data-test-timeout') || '0', 10) || 0
                            }));
                        }").ConfigureAwait(false);

                        int totalRows = rowsJson.GetArrayLength();
                        for (int i = 0; i < totalRows; i++)
                        {
                            var row = rowsJson[i];
                            var typeName = row.GetProperty("typeName").GetString() ?? "";
                            var methodName = row.GetProperty("methodName").GetString() ?? "";
                            var rowTest = new ProjectTest(testableProject, typeName, methodName, testPageUrl);
                            if (row.TryGetProperty("timeoutMs", out var declared) && declared.TryGetInt32(out var declaredMs))
                                rowTest.DeclaredTimeoutMs = declaredMs;

                            // Backend scoping (PMT_LANES) - applied like the name filter, before the
                            // test is ever scheduled.
                            if (!string.IsNullOrEmpty(typeName)) _enumeratedTypeNames.Add(typeName);
                            if (!MatchesLane(laneFilter, typeName))
                            {
                                continue;
                            }

                            if (filter != null && !MatchesFilter(filter, rowTest))
                            {
                                continue;
                            }

                            testableProject.Tests.Add(rowTest);
                        }
                        LogStatus($"Browser tests enumerated: {testableProject.Tests.Count} tests");

                    }
                    catch (Exception ex)
                    {
                        LogStatus($"Error initializing {project.Name}: {ex.Message}");
                        // ⚠️ FAIL THE RUN. This catch used to only log, so a browser that closed on launch
                        // (the bundled Chromium under --disable-software-rasterizer does) dropped EVERY
                        // browser test and the sweep still reported Passed. Found 2026-09-23 red-checking
                        // the WebGPU adapter probe in SpawnDev.VoxelEngine.
                        var evidence = await SaveInitFailureEvidenceAsync(testableProject.Page, Path.Combine(project.Directory, "..", "PlaywrightMultiTest", "WGSLDumps")).ConfigureAwait(false);
                        buildTest.SetError($"{project.Name} failed to initialize - none of its browser tests ran: {ex.Message}\n{evidence}");
                    }
                }
                else if (project.AppProjectType == ProjectType.Exe)
                {
                    // enumerate tests by calling the console app. by default it will return a list of the tests in the exe

                    var testableProject = new TestableConsole
                    {
                        ProjectDetails = project,
                    };
                    TestableProjects.Add(testableProject);

                    var buildTest = new ProjectTest(testableProject, $"Build {project.Name}");
                    testableProject.Tests.Add(buildTest);

                    // build a publish version of the app for testing.
                    // Same MSBuild-worker resilience as the Blazor branch above.
                    LogStatus($"Publishing {project.Name}...");
                    var pubResult = await RunDotnetAsync($"publish \"{project.CsprojPath}\" -c Release -p:BuildInParallel=false -maxcpucount:1", project.Directory).ConfigureAwait(false);
                    LogStatus($"Publish {project.Name}: exit={pubResult}");
                    var publishedBinary = project.ExistingPublishBinary;
                    if (pubResult != 0 || string.IsNullOrEmpty(publishedBinary))
                    {
                        // build failed
                        buildTest.SetError();
                        continue;
                    }

                    // get list of tests by running the exe with a specific argument
                    LogStatus($"Enumerating tests from {Path.GetFileName(publishedBinary)}...");
                    var result = await ProcessRunner.Run(publishedBinary).ConfigureAwait(false);
                    LogStatus($"Enumeration done: exit={result.ExitCode}, lines={result.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries).Length}");
                    var testList = result.Text.Split(new[] { '\n', '\r' }, StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                    foreach (var test in testList)
                    {
                        // get test type name
                        var typeName = test.Split(".")[0];

                        // get test method name — skip lines where the method part is empty (e.g.
                        // console output from initialization code like "[LocalTracker] foo..." that
                        // ends with a dot but has no real method name after it)
                        var parts = test.Split(".");
                        var methodName = parts.Length >= 2 ? parts[1] : "";
                        if (string.IsNullOrWhiteSpace(methodName)) continue;

                        var rowTest = new ProjectTest(testableProject, typeName!, methodName!);

                        // ⚠️ THE SECOND ENUMERATION SITE. PMT_LANES was first applied only at the
                        // browser site; the desktop lane then still ran unfiltered, which looks exactly
                        // like the filter not working.
                        if (!string.IsNullOrEmpty(typeName)) _enumeratedTypeNames.Add(typeName);
                        if (!MatchesLane(laneFilter, typeName))
                        {
                            continue;
                        }

                        if (filter != null && !MatchesFilter(filter, rowTest))
                        {
                            continue;
                        }
                        testableProject.Tests.Add(rowTest);

                        rowTest.TestFunc = async (page) =>
                        {
                            // Subprocess timeout: 10 minutes covers every test that ships with the
                            // demo today plus 1-2 retries inside the subprocess. The slower P2P /
                            // WebRTC paths take 135-260s standalone (LargeBuffer_1MB / 10MB) and
                            // their TestMethod attributes specify 180s / 240s timeouts with up to
                            // RetryCount=2 - PMT's outer timeout has to cover the worst-case retry
                            // budget (3 * 240s = 720s). The TEST method's own [TestMethod
                            // (Timeout=...)] attribute still bounds the in-test work; PMT's outer
                            // timeout only fires if the subprocess itself wedges past the test's
                            // own timeout + retry budget. The previous 120s hardcoded value
                            // pre-empted every WebRTC test that did real peer discovery, even when
                            // the test's own attribute granted 180s+. Bumping to 10 minutes
                            // restores the contract: "PMT respects test-method timeouts."
                            // PMT_DESKTOP_TEST_TIMEOUT_SEC (default 1200) bounds one desktop test process. The 600 s it
                            // replaced was within reach of the VelocityScalar2 radix sorts: 94-445 s on a quiet lane, at or
                            // over 600 s when the cpu lane's other heavy tests overlapped them (two 5.4.9 sweeps, 2026-10-27).
                            var desktopTimeoutMs = (int.TryParse(Environment.GetEnvironmentVariable("PMT_DESKTOP_TEST_TIMEOUT_SEC"), out var desktopSec) && desktopSec > 0 ? desktopSec : 1200) * 1000;
                            // BelowNormal: a desktop test process (the CPU accelerator spreads over every core) still takes every idle
                            // cycle, but no longer starves the browser lane running beside it in Phase A. On NV1080 (i7-4770, 4C/8T)
                            // four of them left the browser lane's Playwright driver 6-12 s stalls between 0.5 s tests (5.4.75 gate,
                            // measured by Lore over CDP, 2026-12-13).
                            var processTime = Stopwatch.StartNew();
                            var result = await ProcessRunner.Run(publishedBinary, rowTest.Name, timeout: desktopTimeoutMs, priority: System.Diagnostics.ProcessPriorityClass.BelowNormal).ConfigureAwait(false);
                            var resultLines = result.Text.Split(new[] { '\n', '\r' }, StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                            // A test's measurements ("[report] ..." lines, e.g. BranchCost_ByFunctionSize_Report) reach the
                            // run log; the browser lanes' reach browser_console.log through the console hook.
                            foreach (var line in resultLines)
                                if (line.StartsWith("[report]", StringComparison.Ordinal))
                                    LogStatus($"{rowTest.Name}: {line}");
                            var testResltTest = resultLines.LastOrDefault(o => o.StartsWith("TEST: "))?.Substring(6);
                            var unitTest = testResltTest != null ? JsonSerializer.Deserialize<UnitTest>(testResltTest) : null;
                            if (unitTest == null)
                            {
                                // No TEST: line means the test process died before reporting (a native crash, a
                                // runtime abort) - say how it exited and what it printed last, not just "failed".
                                var tail = string.Join("\n", resultLines.TakeLast(15));
                                // ProcessRunner kills a process at its limit and reports exit code -1, which read as a crash in the
                                // 5.4.24, 5.4.59 and 5.4.79 gates (the Scalar2 radix sorts).
                                if (result.ExitCode == -1 && processTime.ElapsedMilliseconds >= desktopTimeoutMs)
                                    throw new Exception($"Test run failed: the runner stopped the test process at its {desktopTimeoutMs / 1000} s limit (PMT_DESKTOP_TEST_TIMEOUT_SEC); it had not reported a result. Last output:\n{tail}");
                                throw new Exception($"Test run failed: the test process exited with code {result.ExitCode} (0x{result.ExitCode:X8}) without reporting a result. Last output:\n{tail}");
                            }
                            var stateMessage = unitTest.ResultText;
                            rowTest.Result = unitTest.Result;

                            if (rowTest.Result == TestResult.Unsupported)
                            {
                                if (string.IsNullOrWhiteSpace(stateMessage))
                                {
                                    stateMessage = "Skipped";
                                }
                            }
                            else if (rowTest.Result == TestResult.Error)
                            {
                                // Use the actual error details from the test runner, not just
                                // the result enum name ("Error"). unitTest.Error contains the
                                // real exception message and stack trace.
                                var errorDetail = !string.IsNullOrWhiteSpace(unitTest.Error)
                                    ? unitTest.Error
                                    : stateMessage;
                                if (string.IsNullOrWhiteSpace(errorDetail))
                                {
                                    errorDetail = "Failed";
                                }
                                rowTest.ResultMessage = errorDetail;
                                throw new Exception(errorDetail);
                            }
                            else
                            {
                                if (string.IsNullOrWhiteSpace(stateMessage))
                                {
                                    stateMessage = "Success";
                                }
                            }

                            rowTest.ResultMessage = stateMessage;
                            rowTest.Result = unitTest.Result;
                            var nmtt = true;
                        };
                    }

                    var nmt11 = true;
                }
            }
            // A scope that selects nothing must FAIL, not pass. With PMT_FILTER / PMT_LANES matching zero
            // real tests only the Build rows remain, the run reports "Passed!" and it reads exactly like the
            // scoped test passing. PMT_LANES matches the test CLASS name (DesktopXTests, WebGPUTests, ...),
            // not a lane label like "cpu", which is the easy way to hit this.
            if ((!string.IsNullOrEmpty(filter) || laneFilter != null)
                && TestableProjects.Count > 0
                && !TestableProjects.Any(p => p.Tests.Any(t => t.TestTypeName != null)))
            {
                var scopeTest = new ProjectTest(TestableProjects[0], "PMT scope matched no tests");
                scopeTest.SetError($"PMT_FILTER='{filter}' PMT_LANES='{(laneFilter == null ? "" : string.Join(",", laneFilter))}' selected 0 tests. PMT_LANES matches test class names; the classes here are: {string.Join(", ", _enumeratedTypeNames.Distinct())}");
                TestableProjects[0].Tests.Add(scopeTest);
            }
            LogStatus($"Init() complete. Total projects={TestableProjects.Count}, " +
                $"total tests={TestableProjects.Sum(p => p.Tests.Count)}");
            var nmt = true;
        }
        // Every test class name seen during enumeration, before scoping - named in the "matched no tests" error.
        readonly List<string> _enumeratedTypeNames = new();
        IEnumerable<TestCaseData>? _TestCases;
        public IEnumerable<TestCaseData> TestCases => _TestCases ??= GetPlaywrightTasks();

        /// <summary>
        /// Returns all the tests that are found. This is called before StartUp, so you should not rely on any services or infrastructure being available when this is called. You can return any tests you want to run here, and they will be run by the test runner.
        /// </summary>
        /// <returns></returns>
        public IEnumerable<TestCaseData> GetPlaywrightTasks()
        {
            Debug.WriteLine("GetPlaywrightTasks()");
            foreach (var testableProject in TestableProjects)
            {
                foreach (var test in testableProject.Tests)
                {
                    var testCaseData = new TestCaseData(test).SetName(test.Name).SetCategory(test.TestTypeName ?? test.Name);
                    yield return testCaseData;
                }
            }
            var nmt = true;
            // Playwright-level P2P integration tests (multi-tab real-WebRTC, ~120s timeouts).
            // GATED OFF — P2P backend is on hold (core-6 focus), consistent with the P2P unit
            // tests gated out of the Demo/DemoConsole registrations. Uncomment to re-enable
            // alongside the P2PLogicTests registration blocks in the Program.cs files.
            // The P2PSwarm* helper methods below are retained for that re-enable.
            // foreach (var testableProject in TestableProjects)
            // {
            //     if (testableProject is TestableBlazorWasm)
            //     {
            //         var proj = testableProject;
            //         yield return new TestCaseData(new ProjectTest(proj, "P2PSwarm", "TwoTab_PeerDiscovery")
            //         {
            //             TestFunc = async (page) => await P2PSwarmTwoTabTest(page, (TestableBlazorWasm)proj),
            //         }).SetName("P2PSwarm.TwoTab_PeerDiscovery").SetCategory("P2PSwarm");
            //
            //         yield return new TestCaseData(new ProjectTest(proj, "P2PSwarm", "PeerStability_NoCascadeAfterHandshake")
            //         {
            //             TestFunc = async (page) => await P2PSwarmStabilityTest(page, (TestableBlazorWasm)proj),
            //         }).SetName("P2PSwarm.PeerStability_NoCascadeAfterHandshake").SetCategory("P2PSwarm");
            //
            //         yield return new TestCaseData(new ProjectTest(proj, "P2PSwarm", "RenderMandelbrot_PaintsCanvas")
            //         {
            //             TestFunc = async (page) => await P2PSwarmRenderMandelbrotTest(page, (TestableBlazorWasm)proj),
            //         }).SetName("P2PSwarm.RenderMandelbrot_PaintsCanvas").SetCategory("P2PSwarm");
            //     }
            // }
        }

        /// <summary>
        /// Playwright-level P2P test: drives two tabs via CDP - creates a swarm in tab 1,
        /// joins from tab 2 via the auto-shared join link, verifies peer count goes up,
        /// then closes tab 2 to verify peer dropout.
        ///
        /// Reads ComputeSwarm state via the demo's PublishToHarness mechanism (same hook
        /// WasmP2PBrowserTests.ComputeSwarm_Benchmark_RoundTrips_BetweenTwoPopups uses).
        /// The demo writes <c>computeSwarmState_&lt;testId&gt;</c> to its own window when
        /// <c>?testId=</c> is in the URL; Playwright reads it via Page.EvaluateAsync.
        /// No DOM scraping, no fragile XPath, no fake "tracker can't relay same-context"
        /// excuse - if peer discovery breaks, this test FAILS.
        /// </summary>
        private static async Task P2PSwarmTwoTabTest(IPage page1, TestableBlazorWasm blazorProj)
        {
            var baseUrl = "https://localhost:5451";
            var coordTestId = $"twotab-coord-{Guid.NewGuid():N}".Substring(0, 24);
            var workerTestId = $"twotab-work-{Guid.NewGuid():N}".Substring(0, 24);

            // Tab 1: coordinator. autoCreate=true triggers the create-swarm flow on load.
            var coordPage = await blazorProj.BrowserContext.NewPageAsync();
            coordPage.Console += (_, msg) => LogStatus($"[Coord {msg.Type}] {msg.Text}");

            var coordUrl = $"{baseUrl}/compute?testId={Uri.EscapeDataString(coordTestId)}&autoCreate=true";
            await coordPage.GotoAsync(coordUrl);

            // PublishToHarness writes the state as a JSON STRING via SpawnDev.BlazorJS's
            // serializing JS.Set, so we parse on read. Helper isolates the parse.
            const string parseStateJs = "(k) => { var v = globalThis[k]; return typeof v === 'string' ? JSON.parse(v) : v; }";

            // Wait for the demo to publish a join link to its own window.
            string? joinLink = await WaitForJsValueAsync(coordPage,
                $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.joinLink : null; }}",
                timeoutSeconds: 60,
                label: $"coordinator joinLink for {coordTestId}");

            if (string.IsNullOrEmpty(joinLink) || !joinLink.StartsWith("http"))
                throw new Exception($"Coordinator did not publish a usable joinLink: '{joinLink}'");
            LogStatus($"[P2P TwoTab] Join URL: {joinLink[..Math.Min(80, joinLink.Length)]}...");

            // Tab 2: worker. autojoin=1 skips the consent dialog.
            var separator = joinLink.Contains('?') ? "&" : "?";
            var workerUrl = $"{joinLink}{separator}autojoin=1&testId={Uri.EscapeDataString(workerTestId)}";

            var page2 = await blazorProj.BrowserContext.NewPageAsync();
            page2.Console += (_, msg) => LogStatus($"[Worker {msg.Type}] {msg.Text}");
            try
            {
                await page2.GotoAsync(workerUrl);
                LogStatus("[P2P TwoTab] Worker tab opened, waiting for peer discovery...");

                // Wait for coordinator to see at least one peer. Real WebRTC peer
                // discovery + DTLS over hub.spawndev.com can take up to ~60-80s on
                // a cold tracker connection. Logged per poll so we can see progress.
                var peerCountJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.peerCount : null; }}";
                int lastLogged = -1;
                var peerCount = await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 120,
                    label: "coordinator.peerCount >= 1",
                    predicate: v =>
                    {
                        var n = AsInt(v);
                        if (n.HasValue && n.Value != lastLogged)
                        {
                            LogStatus($"[P2P TwoTab] coord.peerCount={n.Value}");
                            lastLogged = n.Value;
                        }
                        return n.HasValue && n.Value >= 1;
                    });

                var pc = AsInt(peerCount) ?? -1;
                if (pc < 1)
                    throw new Exception($"Coordinator never saw a peer (final peerCount={peerCount}). " +
                        "Check that BrowserContext.NewPageAsync produces distinct WebTorrent PeerIds " +
                        "and the tracker is reachable.");

                LogStatus($"[P2P TwoTab] Peer connected ✓ (coord.peerCount={pc})");

                // Diagnostic: dump peerIds so a phantom-registration bug can be diagnosed
                // when peerCount > 1 (one tab, but the coordinator sees multiple peers).
                var peerIdsJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? JSON.stringify(s.peerIds) : '[]'; }}";
                var peerIdsConnected = await coordPage.EvaluateAsync<string>(peerIdsJs);
                LogStatus($"[P2P TwoTab] peerIds at connected: {peerIdsConnected}");

                // Close worker tab to verify dropout.
                await page2.CloseAsync();
                page2 = null;

                LogStatus("[P2P TwoTab] Worker closed, waiting for peer dropout...");
                // BRRTC-DIAG: probe each poller's state across the dropout window
                try
                {
                    var pcCount = await coordPage.EvaluateAsync<int?>("() => globalThis.__brrtc_pc_count");
                    LogStatus($"[P2P TwoTab][BRRTC-DIAG] pc_count={pcCount}");
                    for (int probe = 0; probe < 18; probe++)
                    {
                        await Task.Delay(5000);
                        var states = await coordPage.EvaluateAsync<string?>(
                            "() => { var n = globalThis.__brrtc_pc_count || 0; var arr = []; for (var i = 1; i <= n; i++) { arr.push(globalThis['__brrtc_pc_' + i] || '?'); } return arr.join(' || '); }");
                        var synthStates = await coordPage.EvaluateAsync<string?>(
                            "() => { var n = globalThis.__brrtc_pc_count || 0; var arr = []; for (var i = 1; i <= n; i++) { var s = globalThis['__brrtc_synth_' + i]; if (s) arr.push('#' + i + ':' + s); } return arr.join(' | '); }");
                        var bridgeOnClose = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_wire_onclose");
                        var bridgeSchedule = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_schedule_unreg");
                        var bridgeUnreg = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_unregister_fired");
                        var bridgeShort = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_short_circuit");
                        var bridgeWireset = await coordPage.EvaluateAsync<string?>("() => globalThis.__bridge_wireset_dump");
                        var pcNow = await coordPage.EvaluateAsync<object?>(peerCountJs);
                        LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s peerCount={pcNow} states={states}");
                        if (!string.IsNullOrEmpty(synthStates))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s synth={synthStates}");
                        if (!string.IsNullOrEmpty(bridgeOnClose))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_onclose={bridgeOnClose}");
                        if (!string.IsNullOrEmpty(bridgeSchedule))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_schedule={bridgeSchedule}");
                        if (!string.IsNullOrEmpty(bridgeUnreg))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_unregister={bridgeUnreg}");
                        if (!string.IsNullOrEmpty(bridgeShort))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_short={bridgeShort}");
                        if (!string.IsNullOrEmpty(bridgeWireset))
                            LogStatus($"[P2P TwoTab][BRRTC-DIAG] t+{(probe+1)*5}s bridge_wireset={bridgeWireset}");
                    }
                } catch (Exception ex) { LogStatus($"[P2P TwoTab][BRRTC-DIAG] probe error: {ex.Message}"); }
                var lastDropLogged = -1;
                var droppedCount = await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 90,
                    label: "coordinator.peerCount returns to 0",
                    predicate: v =>
                    {
                        var n = AsInt(v);
                        if (n.HasValue && n.Value != lastDropLogged)
                        {
                            LogStatus($"[P2P TwoTab] coord.peerCount (post-drop)={n.Value}");
                            lastDropLogged = n.Value;
                        }
                        return AsInt(v) == 0;
                    });

                LogStatus($"[P2P TwoTab] Coordinator peer count after dropout: {droppedCount}");
                LogStatus("[P2P TwoTab] Two-tab peer discovery + dropout: COMPLETE ✓");
            }
            finally
            {
                if (page2 != null)
                {
                    try { await page2.CloseAsync(); } catch { }
                }
                try { await coordPage.CloseAsync(); } catch { }
            }
        }

        /// <summary>
        /// Live-demo regression test: opens coord + worker tabs through the demo's
        /// own `P2PCompute.CreateSwarmAsync` / `JoinSwarmAsync` flow (matching what
        /// the deployed RenderMandelbrot demo does), waits for the BT handshake to
        /// complete, then keeps both tabs open and asserts the connection STAYS
        /// alive without an SCTP cascade.
        ///
        /// Catches the rc.5 dedup-via-dispose cascade trigger that the original
        /// `TwoTab_PeerDiscovery` test missed: TwoTab waited for `peerCount &gt;= 1`
        /// (passes the moment the first peer connects), then immediately closed
        /// the worker tab and waited for `peerCount = 0`. A cascade-induced drop
        /// during the open window is indistinguishable from the worker-close drop
        /// in that flow, so the test passed for the wrong reason.
        ///
        /// This test fails on TWO conditions:
        ///   1. `peerCount` drops below 1 while BOTH tabs are still open (cascade
        ///      took out the connection without anyone closing).
        ///   2. Either tab's browser console emits a string matching the cascade
        ///      signature (`sctp-failure` / `User-Initiated Abort` /
        ///      `sctpCauseCode=12` / `[CH-ERROR-DIAG]`).
        ///
        /// The stability-window length (60s) was chosen because Captain's live repro
        /// 2026-05-03 fired the cascade within ~5-10s of BT handshake completion.
        /// 60s gives generous headroom while staying inside PMT's per-test timeout.
        /// </summary>
        private static async Task P2PSwarmStabilityTest(IPage page1, TestableBlazorWasm blazorProj)
        {
            var baseUrl = "https://localhost:5451";
            var coordTestId = $"stability-coord-{Guid.NewGuid():N}".Substring(0, 26);
            var workerTestId = $"stability-work-{Guid.NewGuid():N}".Substring(0, 26);

            // Capture cascade-signature messages from BOTH tabs into a shared list
            // and assert it's empty at the end. Match against the strings RtcPeer's
            // CH-ERROR-DIAG handler emits when Chromium fires the cascade.
            var cascadeMatches = new System.Collections.Concurrent.ConcurrentBag<string>();
            void ScanForCascade(string source, string text)
            {
                if (string.IsNullOrEmpty(text)) return;
                if (text.Contains("sctp-failure", StringComparison.OrdinalIgnoreCase)
                    || text.Contains("User-Initiated Abort", StringComparison.OrdinalIgnoreCase)
                    || text.Contains("sctpCauseCode=12", StringComparison.OrdinalIgnoreCase)
                    || text.Contains("[CH-ERROR-DIAG]", StringComparison.OrdinalIgnoreCase))
                {
                    cascadeMatches.Add($"[{source}] {text}");
                }
            }

            var coordPage = await blazorProj.BrowserContext.NewPageAsync();
            coordPage.Console += (_, msg) =>
            {
                LogStatus($"[Stability/Coord {msg.Type}] {msg.Text}");
                ScanForCascade("Coord", msg.Text);
            };

            var coordUrl = $"{baseUrl}/compute?testId={Uri.EscapeDataString(coordTestId)}&autoCreate=true";
            await coordPage.GotoAsync(coordUrl);

            const string parseStateJs = "(k) => { var v = globalThis[k]; return typeof v === 'string' ? JSON.parse(v) : v; }";

            string? joinLink = await WaitForJsValueAsync(coordPage,
                $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.joinLink : null; }}",
                timeoutSeconds: 60,
                label: $"coordinator joinLink for {coordTestId}");

            if (string.IsNullOrEmpty(joinLink) || !joinLink.StartsWith("http"))
                throw new Exception($"Coordinator did not publish a usable joinLink: '{joinLink}'");
            LogStatus($"[P2P Stability] Join URL: {joinLink[..Math.Min(80, joinLink.Length)]}...");

            var separator = joinLink.Contains('?') ? "&" : "?";
            var workerUrl = $"{joinLink}{separator}autojoin=1&testId={Uri.EscapeDataString(workerTestId)}";

            var page2 = await blazorProj.BrowserContext.NewPageAsync();
            page2.Console += (_, msg) =>
            {
                LogStatus($"[Stability/Worker {msg.Type}] {msg.Text}");
                ScanForCascade("Worker", msg.Text);
            };

            try
            {
                await page2.GotoAsync(workerUrl);
                LogStatus("[P2P Stability] Worker tab opened, waiting for peer discovery...");

                var peerCountJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.peerCount : null; }}";
                int lastLogged = -1;
                await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 120,
                    label: "coordinator.peerCount >= 1 (initial connect)",
                    predicate: v =>
                    {
                        var n = AsInt(v);
                        if (n.HasValue && n.Value != lastLogged)
                        {
                            LogStatus($"[P2P Stability] coord.peerCount={n.Value}");
                            lastLogged = n.Value;
                        }
                        return n.HasValue && n.Value >= 1;
                    });

                LogStatus("[P2P Stability] Peer connected. Holding both tabs open for 60s, asserting peerCount stays >= 1 with no SCTP cascade...");

                // Stability window: poll every 2s for 60s. peerCount must stay >= 1
                // the entire time. Closing either tab is FORBIDDEN - this is the
                // exact "sit there until they threw an error" scenario from Captain's
                // 2026-05-03 live repro.
                const int stabilitySeconds = 60;
                const int pollIntervalMs = 2000;
                int polls = stabilitySeconds * 1000 / pollIntervalMs;
                int minPeerCount = int.MaxValue;
                int firstDropAtPollIndex = -1;
                for (int i = 0; i < polls; i++)
                {
                    await Task.Delay(pollIntervalMs);
                    var raw = await coordPage.EvaluateAsync<object?>(peerCountJs);
                    var n = AsInt(raw);
                    if (n.HasValue)
                    {
                        if (n.Value < minPeerCount) minPeerCount = n.Value;
                        if (n.Value < 1 && firstDropAtPollIndex < 0)
                        {
                            firstDropAtPollIndex = i;
                            LogStatus($"[P2P Stability] FAIL: coord.peerCount dropped to {n.Value} at t+{(i + 1) * pollIntervalMs / 1000}s while both tabs still open");
                            // Keep polling so we can see what else happens, but the test will fail at the end.
                        }
                        if ((i + 1) % 5 == 0)
                            LogStatus($"[P2P Stability] t+{(i + 1) * pollIntervalMs / 1000}s peerCount={n.Value} (min={minPeerCount})");
                    }
                }

                LogStatus($"[P2P Stability] 60s window complete. minPeerCount={minPeerCount} cascadeMatches={cascadeMatches.Count}");

                if (firstDropAtPollIndex >= 0)
                {
                    var dropTimeSec = (firstDropAtPollIndex + 1) * pollIntervalMs / 1000;
                    throw new Exception(
                        $"P2PSwarm.PeerStability: coord.peerCount dropped below 1 (to {minPeerCount}) at t+{dropTimeSec}s while both tabs were still open. " +
                        $"This is the cascade-trigger regression. cascadeMatches={cascadeMatches.Count}");
                }

                if (cascadeMatches.Count > 0)
                {
                    var sample = string.Join(" | ", cascadeMatches.Take(3));
                    throw new Exception(
                        $"P2PSwarm.PeerStability: detected {cascadeMatches.Count} cascade-signature console message(s) in 60s window even though peerCount stayed >= 1. " +
                        $"Sample: {sample}");
                }

                LogStatus("[P2P Stability] PASS: peerCount stayed >= 1 for 60s with no SCTP cascade signatures observed.");
            }
            finally
            {
                if (page2 != null)
                {
                    try { await page2.CloseAsync(); } catch { }
                }
                try { await coordPage.CloseAsync(); } catch { }
            }
        }

        /// <summary>
        /// Live-demo regression test for the canvas paint pipeline: opens coord +
        /// worker through the demo's own swarm-create / swarm-join flow, waits for
        /// the BT handshake, clicks the Mandelbrot Render button on the coord, and
        /// asserts the canvas contains real (non-uniform) pixel data after the
        /// dispatch completes.
        ///
        /// Catches the 2026-05-03 blank-canvas regression: dispatch succeeded
        /// (timer ticked, "Rendered in 908ms" UI text shown) but the canvas stayed
        /// the dark-blue page background because the manual `PutImageBytes` path
        /// was wired to an `ElementReference` the JS-side `getElementById` could
        /// not resolve. The fix replaced that path with the canonical
        /// `CanvasRendererFactory` pattern; this test guards that flip from
        /// regressing.
        ///
        /// Failure conditions:
        ///   1. Dispatch never reports a timing (UI never shows "Rendered in").
        ///   2. The canvas is still uniform (max-min channel range &lt; 8) after
        ///      the dispatch — the cardinal "blank canvas" symptom.
        /// </summary>
        private static async Task P2PSwarmRenderMandelbrotTest(IPage page1, TestableBlazorWasm blazorProj)
        {
            var baseUrl = "https://localhost:5451";
            var coordTestId = $"render-coord-{Guid.NewGuid():N}".Substring(0, 24);
            var workerTestId = $"render-work-{Guid.NewGuid():N}".Substring(0, 24);

            var coordPage = await blazorProj.BrowserContext.NewPageAsync();
            coordPage.Console += (_, msg) => LogStatus($"[Render/Coord {msg.Type}] {msg.Text}");

            var coordUrl = $"{baseUrl}/compute?testId={Uri.EscapeDataString(coordTestId)}&autoCreate=true";
            await coordPage.GotoAsync(coordUrl);

            const string parseStateJs = "(k) => { var v = globalThis[k]; return typeof v === 'string' ? JSON.parse(v) : v; }";

            string? joinLink = await WaitForJsValueAsync(coordPage,
                $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.joinLink : null; }}",
                timeoutSeconds: 60,
                label: $"coordinator joinLink for {coordTestId}");

            if (string.IsNullOrEmpty(joinLink) || !joinLink.StartsWith("http"))
                throw new Exception($"Coordinator did not publish a usable joinLink: '{joinLink}'");

            var separator = joinLink.Contains('?') ? "&" : "?";
            var workerUrl = $"{joinLink}{separator}autojoin=1&testId={Uri.EscapeDataString(workerTestId)}";

            IPage? page2 = await blazorProj.BrowserContext.NewPageAsync();
            page2.Console += (_, msg) => LogStatus($"[Render/Worker {msg.Type}] {msg.Text}");

            try
            {
                await page2.GotoAsync(workerUrl);

                var peerCountJs = $"() => {{ var s = ({parseStateJs})('computeSwarmState_{coordTestId}'); return s ? s.peerCount : null; }}";
                await WaitForJsValueAsync(coordPage, peerCountJs,
                    timeoutSeconds: 120,
                    label: "coordinator.peerCount >= 1 for render dispatch",
                    predicate: v => { var n = AsInt(v); return n.HasValue && n.Value >= 1; });

                LogStatus("[P2P Render] Peer connected. Clicking Mandelbrot Render button...");

                // The Render button is the one whose handler binds to the
                // _mandelbrotRunning gating field. There's a single 'Render' button
                // on /compute scoped to the Mandelbrot panel.
                await coordPage.GetByText("Render", new() { Exact = true }).First.ClickAsync();

                // Wait up to 60s for the dispatch to finish + UI to publish the
                // _mandelbrotTimeMs timer. The demo writes timing into the same
                // computeSwarmState publish hook (extended in the harness flow).
                var renderedTextLocator = coordPage.Locator("text=Rendered in").First;
                await renderedTextLocator.WaitForAsync(new() { Timeout = 60_000 });
                LogStatus("[P2P Render] Dispatch finished, UI shows 'Rendered in ...'. Sampling canvas...");

                // Sample the Mandelbrot canvas — locate it by its parent containing
                // 'Distributed Mandelbrot' text rather than querySelector('canvas')
                // which would return whichever canvas is first in the DOM (n-body /
                // qr / others). A blank canvas yields range 0; even a faint
                // Mandelbrot has a dark body + bright outer ring, so range >= 8 is
                // conservative.
                var sampleJs = @"
                    () => {
                        var canvases = Array.from(document.querySelectorAll('canvas'));
                        var canvasInfo = canvases.map(c => ({ w: c.width, h: c.height, parentText: (c.parentElement && c.parentElement.innerText || '').slice(0,80), display: getComputedStyle(c).display }));
                        var c = canvases.find(c => {
                            var p = c.parentElement;
                            while (p) {
                                if ((p.innerText || '').includes('Distributed Mandelbrot')) return true;
                                p = p.parentElement;
                            }
                            return false;
                        });
                        if (!c) return { err: 'no Mandelbrot canvas found', allCanvases: canvasInfo };
                        var ctx = c.getContext('2d');
                        if (!ctx) return { err: 'no 2d ctx', canvasInfo: canvasInfo };
                        var w = c.width, h = c.height;
                        if (!w || !h) return { err: 'canvas has zero size: ' + w + 'x' + h };
                        var img = ctx.getImageData(0, 0, w, h);
                        var d = img.data;
                        var minR=255,minG=255,minB=255,maxR=0,maxG=0,maxB=0,nonZero=0;
                        var sampleStride = 64; // sample every 64th pixel
                        for (var i = 0; i < d.length; i += 4 * sampleStride) {
                            var r = d[i], g = d[i+1], b = d[i+2];
                            if (r|g|b) nonZero++;
                            if (r<minR) minR=r; if (r>maxR) maxR=r;
                            if (g<minG) minG=g; if (g>maxG) maxG=g;
                            if (b<minB) minB=b; if (b>maxB) maxB=b;
                        }
                        return { w:w, h:h, minR:minR, maxR:maxR, minG:minG, maxG:maxG, minB:minB, maxB:maxB, nonZero:nonZero, canvasCount: canvases.length };
                    }";

                var sampleResult = await coordPage.EvaluateAsync<JsonElement>(sampleJs);
                LogStatus($"[P2P Render] Canvas sample: {sampleResult}");

                if (sampleResult.TryGetProperty("err", out var errProp))
                    throw new Exception($"Canvas sample failed: {errProp.GetString()}");

                int rangeR = sampleResult.GetProperty("maxR").GetInt32() - sampleResult.GetProperty("minR").GetInt32();
                int rangeG = sampleResult.GetProperty("maxG").GetInt32() - sampleResult.GetProperty("minG").GetInt32();
                int rangeB = sampleResult.GetProperty("maxB").GetInt32() - sampleResult.GetProperty("minB").GetInt32();
                int maxRange = Math.Max(rangeR, Math.Max(rangeG, rangeB));

                if (maxRange < 8)
                    throw new Exception($"Canvas paint regression: blank canvas detected (max channel range={maxRange}). " +
                                        $"R={rangeR}, G={rangeG}, B={rangeB}. The Mandelbrot dispatch reported a timing " +
                                        $"but the canvas pixels are uniform — CanvasRendererFactory paint pipeline broken.");

                LogStatus($"[P2P Render] PASS: canvas painted with non-uniform pixels (max channel range={maxRange}).");
            }
            finally
            {
                if (page2 != null)
                {
                    try { await page2.CloseAsync(); } catch { }
                }
                try { await coordPage.CloseAsync(); } catch { }
            }
        }

        // Polls a JS expression on the page until it returns a non-null value (or one that
        // satisfies the optional predicate). Throws on timeout - no fake skip-on-timeout.
        // Returns the last value seen on the page when the predicate matches.
        private static async Task<object?> WaitForJsValueAsync(IPage page, string jsExpr,
            int timeoutSeconds, string label, Func<object?, bool>? predicate = null)
        {
            var deadline = DateTime.UtcNow.AddSeconds(timeoutSeconds);
            object? lastValue = null;
            while (DateTime.UtcNow < deadline)
            {
                try
                {
                    var raw = await page.EvaluateAsync<object?>(jsExpr);
                    lastValue = raw is JsonElement je
                        ? (je.ValueKind == JsonValueKind.Number ? (object)je.GetInt32()
                           : je.ValueKind == JsonValueKind.String ? je.GetString()
                           : je.ValueKind == JsonValueKind.True ? true
                           : je.ValueKind == JsonValueKind.False ? false
                           : je.ValueKind == JsonValueKind.Null ? null
                           : raw)
                        : raw;
                    if (predicate != null)
                    {
                        if (predicate(lastValue)) return lastValue;
                    }
                    else if (lastValue != null)
                    {
                        return lastValue;
                    }
                }
                catch { /* page navigating or not yet ready */ }
                await Task.Delay(500);
            }
            throw new Exception($"Timeout ({timeoutSeconds}s) waiting for {label}. Last value: {lastValue}");
        }

        // String overload helper - typed wait for a JS expression that returns a string.
        private static async Task<string?> WaitForJsValueAsync(IPage page, string jsExpr,
            int timeoutSeconds, string label)
        {
            var raw = await WaitForJsValueAsync(page, jsExpr, timeoutSeconds, label, v => v is string s && !string.IsNullOrEmpty(s));
            return raw as string;
        }

        // Coerces whatever shape Page.EvaluateAsync returns for a JS number (JsonElement,
        // long, int, double) into a nullable int. Returns null for non-numeric / null.
        private static int? AsInt(object? v) => v switch
        {
            int i => i,
            long l => (int)l,
            double d => (int)d,
            JsonElement je when je.ValueKind == JsonValueKind.Number => je.GetInt32(),
            _ => null,
        };

        // ───────────────────────── Parallel lane scheduler ─────────────────────────
        // The full sweep used to run strictly sequentially: NUnit's [Parallelizable
        // (ParallelScope.Self)] runs the TestCaseSource cases one at a time, and every
        // browser test clicked rows on a single shared Chromium page. This scheduler
        // moves execution into OneTimeSetUp (StartUp) and runs backend "lanes" in
        // parallel, then NUnit's RunTest just reports the cached per-test outcome.
        //
        // Lane model (v1):
        //   Phase A (parallel): browser non-Wasm rows (sequential on the one page) ‖
        //     CPU subprocesses (cap N) ‖ CUDA subprocesses (cap 1, GPU) ‖
        //     OpenCL subprocesses (cap 1, GPU).
        //   Phase B (isolated): Wasm rows alone — Wasm sort kernels spawn
        //     hardwareConcurrency pure-spin barrier workers that STARVE under CPU
        //     oversubscription, so Wasm never overlaps any other CPU-heavy lane.
        // Set PMT_PARALLEL=off to fall back to the original sequential per-case path.

        public sealed record ScheduledOutcome(string Status, string? Message, double DurationMs);
        private readonly System.Collections.Concurrent.ConcurrentDictionary<string, ScheduledOutcome> _outcomes = new();
        public bool ParallelEnabled { get; private set; }
        public bool TryGetOutcome(string name, out ScheduledOutcome outcome) => _outcomes.TryGetValue(name, out outcome!);

        // What a run has done so far. NUnit reports nothing before every phase has ended, so for an hour neither the log nor
        // _ilgpudump/playwright-latest.json said whether a test had failed, or which test was running when a run hung.
        // pmt-live.jsonl in the working directory (PMT_LIVE_FILE): {"start"} when a test starts, {"name","status","ms","error"} when it
        // ended; a start without an end is running. The status log gets one line per failure.
        private readonly object _liveLock = new();
        private StreamWriter? _live;
        private int _liveFailed, _liveDone;

        private void WriteLive(object entry)
        {
            try
            {
                _live ??= new StreamWriter(new FileStream(
                    Environment.GetEnvironmentVariable("PMT_LIVE_FILE") is { Length: > 0 } path ? path : Path.Combine(Environment.CurrentDirectory, "pmt-live.jsonl"),
                    FileMode.Create, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = true };
                _live.WriteLine(System.Text.Json.JsonSerializer.Serialize(entry));
            }
            catch { /* the run matters more than its live file */ }
        }

        private void RecordOutcome(string name, ScheduledOutcome outcome)
        {
            _outcomes[name] = outcome;
            string? error = outcome.Status == "Fail" ? outcome.Message : null;
            lock (_liveLock)
            {
                _liveDone++;
                WriteLive(new { name, status = outcome.Status, ms = Math.Round(outcome.DurationMs, 1), error = error?.Length > 4000 ? error[..4000] : error, at = DateTime.Now.ToString("HH:mm:ss") });
                if (outcome.Status == "Fail")
                    LogStatus($"FAIL {++_liveFailed} (of {_liveDone} done): {name}: {(error ?? "").Split('\n')[0].Trim()}");
            }
        }

        private static int EnvInt(string name, int dflt)
            => int.TryParse(Environment.GetEnvironmentVariable(name), out var v) && v > 0 ? v : dflt;

        // Per-lane concurrency caps (env-overridable). GPU-bound lanes default to 1 to
        // avoid OOM/contention with the browser WebGPU lane sharing the same card.
        private static int CapFor(string lane) => lane switch
        {
            "cpu" => EnvInt("PMT_CPU_PARALLELISM", 4),
            "cuda" => EnvInt("PMT_CUDA_PARALLELISM", 1),
            "opencl" => EnvInt("PMT_OPENCL_PARALLELISM", 1),
            _ => EnvInt("PMT_DESKTOP_PARALLELISM", 4),
        };

        /// <summary>PMT_CONSOLE_ALL=1: browser_console.log gets EVERY console line, not only errors and the tagged traces (a runtime
        /// that aborts through console.log left no line at all).</summary>
        private static readonly bool ConsoleAll = Environment.GetEnvironmentVariable("PMT_CONSOLE_ALL") == "1";

        private static bool IsWasm(ProjectTest t) => (t.TestTypeName ?? "").Contains("Wasm", StringComparison.OrdinalIgnoreCase);

        /// <summary>
        /// Tests that fill the GPU's memory ON PURPOSE (to check reclaim before the driver spills) and then measure the free
        /// memory left. In Phase A another lane on the same card (the browser's WebGPU lane, OpenCL) allocates in that window
        /// and the measurement fails: the 5.4.63 gate (2026-12-01) failed Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating
        /// with "free device memory fell to 0 MiB", and the same test passed 3 of 3 alone. They run in Phase C: last, alone, after the browser has closed.
        /// Tests named <c>*_DeviceExclusive</c> run there too (MaxBufferLength_AtTheLimitAllocatesAndBinds_DeviceExclusive: one
        /// buffer of the backend's whole per-buffer limit, up to 2 GiB on WebGPU, which concurrent lanes on the card must not race).
        /// Tests that measure (<c>*_Report</c>, <c>*Benchmark*</c>) as well: beside another lane on the same card their times mean nothing.
        /// </summary>
        private static bool IsDeviceExclusive(ProjectTest t) =>
            (t.TestMethodName ?? t.Name).StartsWith("Tests_MemoryPressure_", StringComparison.Ordinal)
            || (t.TestMethodName ?? t.Name).EndsWith("_DeviceExclusive", StringComparison.Ordinal)
            || IsMeasurement(t);

        private static bool IsMeasurement(ProjectTest t) =>
            (t.TestMethodName ?? t.Name).EndsWith("_Report", StringComparison.Ordinal)
            || (t.TestMethodName ?? t.Name).Contains("Benchmark", StringComparison.Ordinal);

        /// <summary>
        /// The radix sorts on the two-lane Velocity accelerator: 17 tests, 28 % of the CPU lane's process time in the 5.4.79 gate
        /// (2026-12-16). Beside other CPU-heavy tests they slow down far more than their share: RadixSortDescending4MTest takes 66 s
        /// alone, took 248-694 s in earlier gates, and reached the 1,200 s limit in that one. They run in Phase C: last, one at a time.
        /// </summary>
        private static bool IsCpuExclusive(ProjectTest t) =>
            t.TestTypeName == "VelocityScalar2Tests"
            && (t.TestMethodName ?? t.Name).StartsWith("RadixSort", StringComparison.Ordinal);

        // Substring, case-insensitive match against a test's full name / type / method.
        // ── PMT_LANES: run only the named backend lanes ────────────────────────────────────────────
        //
        // 🔴 WHY THIS EXISTS. The standing rule is FAST BACKENDS FIRST - CUDA (desktop) + WebGPU
        // (browser) for iteration, with the full six-backend sweep saved for the release gate. PMT had
        // PMT_FILTER (by test NAME) but no way to scope by BACKEND, so a one-question check on WebGPU
        // still ran the same test on CPU, WebGL and Wasm. TJ, 2026-09-15: "FUCK CPU AND EVERYTHING ELSE
        // RIGHT NOW UNTIL YOU GET THE 2 MAIN BACKENDS WORKING PERFECTLY ... that way we are not wasting
        // time testing shit code on shit backends that takes forever."
        //
        //   PMT_LANES=WebGPU,Cuda     iterate on the two that matter
        //   (unset)                   every lane, which is what a release gate wants
        //
        // Matched against the TEST CLASS name (WebGPUTests, CudaTests, OpenCLTests, CPUTests,
        // WebGLTests, WasmTests, ...), substring, case-insensitive - so "WebGPU" also selects
        // WebGPUNoSubgroupsTests, which is what you want when scoping to a backend.
        //
        // ⚠️ APPLY IT AT BOTH ENUMERATION SITES. Ported from SpawnDev.ILGPU.ML, where it was first
        // wired into the browser site only - the desktop lane then still ran unfiltered and pegged all
        // 12 cores, which reads exactly like the filter not working at all.
        private static string[]? LaneFilter()
        {
            var env = Environment.GetEnvironmentVariable("PMT_LANES");
            if (string.IsNullOrWhiteSpace(env)) return null;
            return env.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        }

        // The starts of the lane names that only one of the two test programs has. A run for lanes of one of them does not publish and start the other one:
        // that takes minutes, and the desktop program opens every graphics driver of the PC.
        private static readonly string[] BrowserLaneNames = { "WebGPU", "WebGL", "Wasm" };
        private static readonly string[] DesktopLaneNames = { "Cuda", "CuRand", "NvJpeg", "OpenCL", "CPU", "Velocity", "Autolykos" };

        /// <summary>True if PMT_LANES names lanes of the other test program only.</summary>
        private static bool IsLeftOut(string[]? lanes, ProjectType type)
        {
            var others = type switch { ProjectType.BlazorWasm => DesktopLaneNames, ProjectType.Exe => BrowserLaneNames, _ => null };
            return lanes is { Length: > 0 } && others != null && lanes.All(lane => others.Any(name => lane.StartsWith(name, StringComparison.OrdinalIgnoreCase)));
        }

        private static bool MatchesLane(string[]? lanes, string? testTypeName)
        {
            if (lanes == null) return true;
            if (testTypeName == null) return false;
            foreach (var lane in lanes)
                if (testTypeName.Contains(lane, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        // Comma-separated = OR. A single substring cannot select two unrelated suites (say a feature
        // and its regression guard) without also dragging in everything whose name happens to share a
        // prefix; the alternative was two full PMT invocations, each paying the publish + static-server
        // + Chromium-launch cost again. Ported from SpawnDev.ILGPU.ML.
        // A term with ! in front leaves tests out: "Sort,!Pairs" is every sort but the pairs, "!_Report" everything but the
        // measurements (two of them take ten minutes each on a machine without a GPU, and the tests behind them time out).
        private static bool MatchesFilter(string filter, ProjectTest t)
        {
            bool Has(string term) => (t.Name?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false)
                || (t.TestTypeName?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false)
                || (t.TestMethodName?.Contains(term, StringComparison.OrdinalIgnoreCase) ?? false);
            var terms = filter.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
            var wanted = terms.Where(term => term[0] != '!').ToArray();
            if (terms.Any(term => term[0] == '!' && term.Length > 1 && Has(term[1..]))) return false;
            return wanted.Length == 0 || wanted.Any(Has);
        }

        private static string DesktopLaneOf(string? typeName) => (typeName ?? "") switch
        {
            "CudaTests" or "CudaNoLibDeviceTests" or "CudaKernelStoreTests" or "CuRandTests" or "NvJpegTests" => "cuda",
            "OpenCLTests" or "OpenCLKernelStoreTests" => "opencl",
            _ => "cpu", // CPUTests + capability/logic test classes (fast, CPU-bound)
        };

        /// <summary>
        /// Called after tests are enumerated, before NUnit runs the cases. When parallel
        /// scheduling is enabled this runs the entire sweep in lanes and caches outcomes;
        /// RunTest then reports them. With PMT_PARALLEL=off this is a no-op and RunTest
        /// executes each test live (original sequential behaviour).
        /// </summary>
        public async Task StartUp()
        {
            Debug.WriteLine("StartUp()");
            ParallelEnabled = !string.Equals(Environment.GetEnvironmentVariable("PMT_PARALLEL"), "off", StringComparison.OrdinalIgnoreCase);
            if (!ParallelEnabled)
            {
                LogStatus("Parallel scheduler DISABLED (PMT_PARALLEL=off) — NUnit runs cases sequentially.");
                return;
            }
            await RunScheduledAsync().ConfigureAwait(false);
        }

        private async Task RunScheduledAsync()
        {
            var swAll = Stopwatch.StartNew();
            var blazor = TestableProjects.OfType<TestableBlazorWasm>().FirstOrDefault();

            // Trivial/build tests (no TestTypeName) — record their preset result instantly.
            foreach (var proj in TestableProjects)
                foreach (var t in proj.Tests.Where(t => t.TestTypeName == null))
                    await ExecuteAndCaptureAsync(t, null).ConfigureAwait(false);

            // ── Phase A: non-Wasm browser lane ‖ desktop lanes ──────────────────────
            var phaseA = new List<Task>();

            foreach (var console in TestableProjects.OfType<TestableConsole>())
            {
                foreach (var laneGroup in console.Tests
                             .Where(t => t.TestTypeName != null && !IsDeviceExclusive(t) && !IsCpuExclusive(t))
                             .GroupBy(t => DesktopLaneOf(t.TestTypeName)))
                {
                    var tests = laneGroup.ToList();
                    var cap = CapFor(laneGroup.Key);
                    LogStatus($"Phase A desktop lane '{laneGroup.Key}': {tests.Count} tests, cap={cap}");
                    phaseA.Add(RunLaneConcurrentAsync(tests, cap, null));
                }
            }

            // PMT_REMOTE=browserstack with more than one session: every browser test class is a lane of its own, spread over
            // BrowserStack browsers that run in parallel (Wasm too: on remote machines it starves nothing here). Phase B skips.
            bool remoteSharded = false;
            if (blazor?.Page != null && BrowserStackRemote.Enabled && BrowserStackRemote.Sessions > 1)
            {
                var groups = blazor.Tests.Where(t => t.TestTypeName != null && !IsDeviceExclusive(t))
                    .GroupBy(t => t.TestTypeName!).OrderByDescending(g => g.Count()).ToList();
                int n = Math.Min(BrowserStackRemote.Sessions, Math.Max(1, groups.Count));
                var bins = Enumerable.Range(0, n).Select(_ => new List<ProjectTest>()).ToList();
                foreach (var g in groups) bins.OrderBy(b => b.Count).First().AddRange(g);
                for (int i = 0; i < n; i++)
                    LogStatus($"Phase A BrowserStack session {i}: {bins[i].Count} tests ({string.Join(", ", bins[i].Select(t => t.TestTypeName).Distinct())})");
                phaseA.Add(RunRemoteShardsAsync(blazor, bins));
                remoteSharded = true;
            }
            else if (blazor?.Page != null)
            {
                var nonWasm = blazor.Tests.Where(t => t.TestTypeName != null && !IsWasm(t) && !IsDeviceExclusive(t)).ToList();
                LogStatus($"Phase A browser non-Wasm lanes: {nonWasm.Count} tests (sequential, each test class on a page of its own)");
                phaseA.Add(RunBrowserLanesAsync(nonWasm, blazor));
            }

            await Task.WhenAll(phaseA).ConfigureAwait(false);
            LogStatus($"Phase A complete in {swAll.Elapsed:hh\\:mm\\:ss}.");

            LogStatus("Starting Phase B (Wasm, isolated)...");

            // ── Phase B: Wasm lane alone (no other CPU-heavy lane running) ──────────
            if (blazor?.Page != null && !remoteSharded)
            {
                // Recycle the page before Phase B: Phase A just ran ~4000 sequential
                // WebGPU/WebGL dispatches (shader compiles, GPU buffers, JS closures) on this
                // ONE long-lived tab. Left unrecycled, a full sweep occasionally crashes the
                // renderer partway through Phase B with "Target page, context or browser has
                // been closed", cascading a false "Fail" onto every remaining Wasm test even
                // though none of them are actually broken (2026-09-22, TJ's manual full-suite
                // run: 671 Wasm tests all failed with that exact message once the crash hit).
                // A fresh page for the isolated, memory-heavy Wasm phase gives it a clean heap.
                //
                // ONLY recycle here and between two test classes (RunBrowserLanesAsync), where all of the
                // page's work is drained - NOT periodically mid-lane. A first attempt recycled every
                // 500 tests DURING Phase A and that made things categorically worse: recycling
                // while WebGPU resources from the immediately-preceding dispatches are still
                // live crashed the browser CONTEXT itself (not just the page), and because that
                // exception was unhandled it killed OneTimeSetUp entirely - all 4489 tests
                // reported Failed instead of just the tail. RecyclePageAsync is defensive
                // (never throws) as a second line of defense, but the real fix is simply not
                // disturbing the page while Phase A is still mid-flight.
                await RecyclePageAsync(blazor).ConfigureAwait(false);
                var wasm = blazor.Tests.Where(t => t.TestTypeName != null && IsWasm(t) && !IsDeviceExclusive(t)).ToList();   // Phase C runs those (once: a second Run of a row that already passed reads as "never ran")
                LogStatus($"Phase B Wasm lane: {wasm.Count} tests (isolated, sequential)");
                await RunLaneSequentialAsync(wasm, blazor).ConfigureAwait(false);
            }

            // ── Phase C: tests that fill the GPU's memory or measure times, LAST and alone (see IsDeviceExclusive) ──
            // Not between A and B: the browser's GPU process still held and released memory there, and the 5.4.64 gate failed
            // Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating in that slot too ("free device memory fell to 148 MiB"; 3 of 3 alone).
            // So any browser one runs while the page is up, then the browser CLOSES (Shutdown tolerates that), then the desktop ones run
            // with nothing else of this run on the card.
            var exclusiveDesktop = TestableProjects.OfType<TestableConsole>()
                .SelectMany(c => c.Tests.Where(t => t.TestTypeName != null && IsDeviceExclusive(t))).ToList();
            if (blazor?.Page != null)
            {
                var exclusiveBrowser = blazor.Tests.Where(t => t.TestTypeName != null && IsDeviceExclusive(t)).ToList();
                if (exclusiveBrowser.Count > 0) await RunLaneSequentialAsync(exclusiveBrowser, blazor).ConfigureAwait(false);
            }
            if (exclusiveDesktop.Count > 0)
            {
                if (blazor != null)
                {
                    try { if (blazor.Page != null) await blazor.Page.CloseAsync().WaitAsync(TimeSpan.FromSeconds(15)).ConfigureAwait(false); } catch { }
                    try { if (blazor.BrowserContext != null) await blazor.BrowserContext.CloseAsync().WaitAsync(TimeSpan.FromSeconds(15)).ConfigureAwait(false); } catch { }
                    try { if (blazor.Browser != null) await blazor.Browser.CloseAsync().WaitAsync(TimeSpan.FromSeconds(30)).ConfigureAwait(false); } catch { }
                    await CloseRemoteShardsAsync().ConfigureAwait(false);
                    BrowserStackRemote.Stop();
                    await Task.Delay(3000).ConfigureAwait(false);   // the GPU process exits and its memory returns to the device
                    LogStatus("Browser closed for Phase C (its GPU process held device memory).");
                }
                LogStatus($"Phase C device-exclusive: {exclusiveDesktop.Count} tests, one at a time, nothing else running");
                await RunLaneConcurrentAsync(exclusiveDesktop, 1, null).ConfigureAwait(false);
            }
            var exclusiveCpu = TestableProjects.OfType<TestableConsole>()
                .SelectMany(c => c.Tests.Where(t => t.TestTypeName != null && IsCpuExclusive(t) && !IsDeviceExclusive(t))).ToList();
            if (exclusiveCpu.Count > 0)
            {
                LogStatus($"Phase C cpu-exclusive: {exclusiveCpu.Count} tests, one at a time, nothing else running");
                await RunLaneConcurrentAsync(exclusiveCpu, 1, null).ConfigureAwait(false);
            }

            LogStatus($"All scheduled tests complete in {swAll.Elapsed:hh\\:mm\\:ss} ({_outcomes.Count} outcomes cached).");
            ReportDurations();
        }

        /// <summary>
        /// The real per-test durations, measured when each test ran. The trx only has NUnit's replay of the cached
        /// outcome (0.0-0.1 s each), so a run's slowest tests were invisible (Rule 12). Prints the 20 slowest to the
        /// log and writes every one to <c>PMT_DURATIONS_FILE</c> (default: pmt-durations.json in the working
        /// directory) as [{ "name", "status", "ms" }], slowest first.
        /// </summary>
        private void ReportDurations()
        {
            var all = _outcomes.Select(kv => (Name: kv.Key, kv.Value.Status, kv.Value.DurationMs))
                .OrderByDescending(o => o.DurationMs).ToList();
            foreach (var o in all.Take(20))
                LogStatus($"SLOWEST {o.DurationMs / 1000.0,8:0.00}s {o.Status,-7} {o.Name}");
            try
            {
                var path = Environment.GetEnvironmentVariable("PMT_DURATIONS_FILE");
                if (string.IsNullOrEmpty(path))
                    path = Path.Combine(Environment.CurrentDirectory, "pmt-durations.json");
                var json = System.Text.Json.JsonSerializer.Serialize(
                    all.Select(o => new { name = o.Name, status = o.Status, ms = Math.Round(o.DurationMs, 1) }));
                File.WriteAllText(path, json);
                LogStatus($"Per-test durations ({all.Count}) written to {path}");
            }
            catch (Exception ex)
            {
                LogStatus($"Per-test durations not written: {ex.Message}");
            }
        }

        /// <summary>
        /// Runs the browser tests class by class, each on a fresh page. A page's .NET heap never shrinks and ends at 2 GB: WebGPUTests, WebGPUNoSubgroupsTests
        /// and WebGLTests shared one, the first two left it at 2 GB, and six large WebGL tests failed with OutOfMemoryException (gate of 5.4.99,
        /// 2026-12-25). WebGLTests alone needs 775 MB.
        /// </summary>
        private async Task RunBrowserLanesAsync(List<ProjectTest> tests, TestableBlazorWasm blazor)
        {
            bool first = true;
            foreach (var lane in tests.GroupBy(t => t.TestTypeName))
            {
                if (!first) await RecyclePageAsync(blazor).ConfigureAwait(false);
                first = false;
                await RunLaneSequentialAsync(lane.ToList(), blazor).ConfigureAwait(false);
            }
        }

        private async Task RunLaneSequentialAsync(List<ProjectTest> tests, TestableBlazorWasm blazor)
        {
            // Hard cap per browser test. A page whose JS thread is wedged never answers a Playwright evaluate (no timeout of
            // its own), so without this one hung test stalls the whole run forever (2026-10-13: an AOT run sat 90 minutes in
            // IsBlazorErrorVisible after a Mono assertion). Above the 10-minute wait for the Run button so slow tests still finish.
            var hardTimeout = TimeSpan.FromSeconds(int.TryParse(Environment.GetEnvironmentVariable("PMT_BROWSER_TEST_TIMEOUT_SEC"), out var sec) && sec > 0 ? sec : 720);
            int done = 0;
            double heap = 0;
            foreach (var t in tests)
            {
                if (done++ % 200 == 0) heap = await LogPageMemoryAsync(blazor, $"before test {done} of {tests.Count}, {t.Name}").ConfigureAwait(false);
                // flat, not raised for a test that declares more of its own (TJ's rule, see ProjectTest.DeclaredTimeoutMs)
                var testTimeout = hardTimeout;
                var run = ExecuteAndCaptureAsync(t, blazor.Page);
                if (await Task.WhenAny(run, Task.Delay(testTimeout)).ConfigureAwait(false) != run)
                {
                    RecordOutcome(t.Name, new ScheduledOutcome("Fail", $"Test {t.Name} failed with error: no response from the page after {testTimeout.TotalSeconds:0}s (page hung)", testTimeout.TotalMilliseconds));
                    t.PageRuntimeDead = true;
                }
                // A test that left no result killed the page's runtime (2026-10-13: a Mono AOT assertion). Without a
                // fresh page every later test in the lane fails too, so one crash would hide the rest of the run.
                if (t.PageRuntimeDead)
                {
                    LogStatus($"{t.Name} left no result (page runtime dead) - recycling the page");
                    await RecyclePageAsync(blazor).ConfigureAwait(false);
                    heap = 0;
                }
                else heap = await LogPageGrowthAsync(blazor, t.Name, heap).ConfigureAwait(false);
            }
        }

        const string PageHeapScript = "() => globalThis.getDotnetRuntime?.(0)?.localHeapViewU8?.().byteLength ?? 0";

        /// <summary>
        /// Names the test that made the page's .NET heap grow, with what is still in use after a collection: a heap that grows
        /// while little is in use is large arrays, one that grows with what is in use is memory somebody keeps. Returns the size.
        /// </summary>
        private static async Task<double> LogPageGrowthAsync(TestableBlazorWasm blazor, string test, double before)
        {
            try
            {
                var bytes = await blazor.Page.EvaluateAsync<double>(PageHeapScript).WaitAsync(TimeSpan.FromSeconds(10)).ConfigureAwait(false);
                if (bytes <= before) return before;
                LogStatus($"Page memory: .NET heap {before / (1024 * 1024):0} -> {bytes / (1024 * 1024):0} MB in {test}, in use after a collection {await PageMemoryInUseAsync(blazor).ConfigureAwait(false):0} MB");
                return bytes;
            }
            catch
            {
                return before; // the page is gone or busy: the test's own result says so
            }
        }

        private static async Task<double> PageMemoryInUseAsync(TestableBlazorWasm blazor) =>
            await blazor.Page.EvaluateAsync<double>("() => (globalThis.pageMemoryInUse?.() ?? -1) / (1024 * 1024)")
                .WaitAsync(TimeSpan.FromSeconds(10)).ConfigureAwait(false);

        /// <summary>
        /// Logs how large the page's .NET heap has become. All tests of a lane share one page, and the heap only grows (up to
        /// 2 GB): a test that keeps memory makes a later, larger one fail with OutOfMemoryException.
        /// </summary>
        private static async Task<double> LogPageMemoryAsync(TestableBlazorWasm blazor, string when)
        {
            try
            {
                var bytes = await blazor.Page.EvaluateAsync<double>(PageHeapScript).WaitAsync(TimeSpan.FromSeconds(10)).ConfigureAwait(false);
                LogStatus($"Page memory: .NET heap {bytes / (1024 * 1024):0} MB, in use after a collection {await PageMemoryInUseAsync(blazor).ConfigureAwait(false):0} MB ({when})");
                return bytes;
            }
            catch (Exception ex)
            {
                LogStatus($"Page memory: not read, {ex.Message.Split('\n')[0]} ({when})");
                return 0;
            }
        }

        /// <summary>
        /// Closes the shared Blazor WASM test page and opens a fresh one at the same test URL,
        /// re-waiting for the test table to render, then updates <paramref name="blazor"/>.Page
        /// so subsequent dispatches use it. See the Phase-A/B boundary call site's comment for
        /// why this exists (bounding a single page's memory growth across thousands of
        /// sequential WebGPU/WebGL/Wasm dispatches). The context-level console hook registered
        /// once in Init() (<c>BrowserContext.Page += ...</c>) fires for this new page too, so
        /// diagnostic console capture keeps working across a recycle with no extra wiring.
        ///
        /// Never throws: this runs inside NUnit's OneTimeSetUp (StartUp -> RunScheduledAsync),
        /// which has no per-test exception boundary - an unhandled exception here previously
        /// took down the ENTIRE sweep (all 4489 tests reported Failed) instead of just the
        /// tests that actually depend on a working page. If the recycle itself fails (the
        /// browser/context is already in a bad state), log it and leave
        /// <paramref name="blazor"/>.Page as whatever it was - callers then fail individually
        /// and recoverably through ExecuteAndCaptureAsync's own try/catch, same as before this
        /// method existed.
        /// </summary>
        /// <summary>
        /// Keeps what a page that never showed its test table was doing (2026-11-24: TJ saw the page not load; the next run
        /// had already overwritten browser_console.log): the console log, a screenshot and the boot state, in a folder of their
        /// own that later runs do not touch.
        /// </summary>
        private static async Task<string> SaveInitFailureEvidenceAsync(Microsoft.Playwright.IPage? page, string wgslDumpDir)
        {
            try
            {
                var dir = Path.Combine(wgslDumpDir, "init_failure_" + DateTime.Now.ToString("yyyyMMdd_HHmmss"));
                Directory.CreateDirectory(dir);
                var consoleLog = Path.Combine(wgslDumpDir, "browser_console.log");
                if (File.Exists(consoleLog)) File.Copy(consoleLog, Path.Combine(dir, "browser_console.log"), true);
                if (page == null) return $"(evidence: {dir}; no page was created)";
                string state = "(not read)";
                try
                {
                    state = await page.EvaluateAsync<string>(@"() => JSON.stringify({
                        url: location.href, ready: document.readyState,
                        errorUi: getComputedStyle(document.getElementById('blazor-error-ui') ?? document.body).display,
                        loading: document.documentElement.style.getPropertyValue('--blazor-load-percentage'),
                        body: document.body?.innerText?.slice(0, 600),
                        tables: document.querySelectorAll('table').length,
                        framework: performance.getEntriesByType('resource').filter(r => r.name.includes('/_framework/'))
                            .map(r => [r.name.split('/').pop(), Math.round(r.startTime), Math.round(r.responseEnd), r.transferSize, r.responseStatus])
                            .sort((a, b) => b[2] - a[2]).slice(0, 25),
                        frameworkCount: performance.getEntriesByType('resource').filter(r => r.name.includes('/_framework/')).length,
                        now: Math.round(performance.now())
                    }, null, 1)").WaitAsync(TimeSpan.FromSeconds(10)).ConfigureAwait(false);
                }
                catch (Exception ex) { state = "page did not answer: " + ex.Message; }
                File.WriteAllText(Path.Combine(dir, "state.json"), state);
                try { await page.ScreenshotAsync(new() { Path = Path.Combine(dir, "page.png"), Timeout = 10000 }).ConfigureAwait(false); } catch { }
                return $"(evidence: {dir})";
            }
            catch (Exception ex) { return "(no evidence saved: " + ex.Message + ")"; }
        }

        readonly List<TestableBlazorWasm> _remoteShards = new();

        /// <summary>Runs <paramref name="bins"/>[0] on the main page and every other bin on a BrowserStack browser of its own,
        /// all at once. A shard that cannot open fails its tests with the reason instead of stopping the run.</summary>
        private async Task RunRemoteShardsAsync(TestableBlazorWasm blazor, List<List<ProjectTest>> bins)
        {
            var runs = new List<Task> { RunLaneSequentialAsync(bins[0], blazor) };
            for (int i = 1; i < bins.Count; i++)
            {
                var bin = bins[i];
                int index = i;
                runs.Add(Task.Run(async () =>
                {
                    TestableBlazorWasm shard;
                    try { shard = await OpenRemoteShardAsync(blazor, index).ConfigureAwait(false); }
                    catch (Exception ex)
                    {
                        LogStatus($"BrowserStack session {index} did not open: {ex.Message}");
                        foreach (var t in bin)
                            RecordOutcome(t.Name, new ScheduledOutcome("Fail", $"Test {t.Name} failed with error: BrowserStack session {index} did not open: {ex.Message}", 0));
                        return;
                    }
                    await RunLaneSequentialAsync(bin, shard).ConfigureAwait(false);
                }));
            }
            await Task.WhenAll(runs).ConfigureAwait(false);
        }

        private async Task<TestableBlazorWasm> OpenRemoteShardAsync(TestableBlazorWasm main, int index)
        {
            var (browser, context) = await BrowserStackRemote.OpenSessionAsync(main.Playwright, LogStatus, $"session {index}").ConfigureAwait(false);
            var shard = new TestableBlazorWasm
            {
                ProjectDetails = main.ProjectDetails,
                Playwright = main.Playwright,
                Server = main.Server,
                TestPage = main.TestPage,
                Browser = browser,
                BrowserContext = context,
            };
            lock (_remoteShards) _remoteShards.Add(shard);
            // the reports and errors of this session's pages go to the same browser_console.log, labeled
            var consoleLog = Path.Combine(main.ProjectDetails.Directory, "..", "PlaywrightMultiTest", "WGSLDumps", "browser_console.log");
            void Hook(IPage page)
            {
                page.Console += (_, msg) =>
                {
                    if (msg.Type == "error" || msg.Text.Contains("[report]") || ConsoleAll)
                        try { lock (_remoteShards) File.AppendAllText(consoleLog, $"[bs{index}][{msg.Type}] {msg.Text}\n---END_MSG---\n"); } catch { }
                };
            }
            context.Page += (_, p) => { try { Hook(p); } catch { } };
            shard.Page = await context.NewPageAsync().ConfigureAwait(false);
            var url = new Uri(new Uri("https://localhost:5451/"), main.TestPage).ToString();
            await shard.Page.GotoAsync(url, new() { Timeout = 180000 }).ConfigureAwait(false);
            await shard.Page.WaitForSelectorAsync("table.unit-test-ready", new() { Timeout = 180000 }).ConfigureAwait(false);
            LogStatus($"BrowserStack session {index}: test page ready");
            return shard;
        }

        private async Task CloseRemoteShardsAsync()
        {
            List<TestableBlazorWasm> shards;
            lock (_remoteShards) { shards = _remoteShards.ToList(); _remoteShards.Clear(); }
            foreach (var s in shards)
            {
                try { if (s.BrowserContext != null) await s.BrowserContext.CloseAsync().WaitAsync(TimeSpan.FromSeconds(15)).ConfigureAwait(false); } catch { }
                try { if (s.Browser != null) await s.Browser.CloseAsync().WaitAsync(TimeSpan.FromSeconds(30)).ConfigureAwait(false); } catch { }
            }
        }

        internal async Task RecyclePageAsync(TestableBlazorWasm blazor)
        {
            try
            {
                var oldPage = blazor.Page;
                var newPage = await blazor.BrowserContext.NewPageAsync().ConfigureAwait(false);
                var testPageUrl = new Uri(new Uri("https://localhost:5451/"), blazor.TestPage).ToString();
                if (string.Equals(Environment.GetEnvironmentVariable("PMT_WASM_SIMD"), "off", StringComparison.OrdinalIgnoreCase))
                    testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "wasmsimd=off";
                if (string.Equals(Environment.GetEnvironmentVariable("PMT_WASM_SCF"), "off", StringComparison.OrdinalIgnoreCase))
                    testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "wasmscf=off";
                if (string.Equals(Environment.GetEnvironmentVariable("PMT_WASM_HOMES"), "off", StringComparison.OrdinalIgnoreCase))
                    testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "wasmhomes=off";
                if (string.Equals(Environment.GetEnvironmentVariable("PMT_WEBGPU_VERIFY"), "on", StringComparison.OrdinalIgnoreCase))
                    testPageUrl += (testPageUrl.Contains('?') ? "&" : "?") + "webgpuverify=on";
                LogStatus($"Recycling browser page (memory hygiene) -> {testPageUrl}");
                await newPage.GotoAsync(testPageUrl).ConfigureAwait(false);
                await newPage.WaitForSelectorAsync("table.unit-test-ready", new() { Timeout = 30000 }).ConfigureAwait(false);
                blazor.Page = newPage;
                // Bounded: closing a page whose JS thread is wedged can hang too.
                try { await oldPage.CloseAsync().WaitAsync(TimeSpan.FromSeconds(15)).ConfigureAwait(false); } catch { }
            }
            catch (Exception ex)
            {
                LogStatus($"Page recycle failed, continuing with the existing page: {ex.Message}");
            }
        }

        private async Task RunLaneConcurrentAsync(List<ProjectTest> tests, int cap, IPage? page)
        {
            using var sem = new SemaphoreSlim(cap, cap);
            var tasks = tests.Select(async t =>
            {
                await sem.WaitAsync().ConfigureAwait(false);
                try { await ExecuteAndCaptureAsync(t, page!).ConfigureAwait(false); }
                finally { sem.Release(); }
            });
            await Task.WhenAll(tasks).ConfigureAwait(false);
        }

        /// <summary>
        /// Runs one test via its existing TestFunc (browser = click row on the given page;
        /// desktop = spawn subprocess) and records the outcome. Mirrors the verdict logic
        /// in UnitTest1.RunTest so cached + live paths agree.
        /// </summary>
        private async Task ExecuteAndCaptureAsync(ProjectTest test, IPage? page)
        {
            lock (_liveLock) WriteLive(new { start = test.Name, at = DateTime.Now.ToString("HH:mm:ss") });
            var sw = Stopwatch.StartNew();
            try
            {
                await test.TestFunc(page!).ConfigureAwait(false);
                sw.Stop();
                var status = test.Result == TestResult.Unsupported ? "Skip" : "Pass";
                RecordOutcome(test.Name, new ScheduledOutcome(status, test.ResultMessage, sw.Elapsed.TotalMilliseconds));
            }
            catch (Exception ex)
            {
                sw.Stop();
                RecordOutcome(test.Name, new ScheduledOutcome("Fail", ex.Message, sw.Elapsed.TotalMilliseconds));
            }
        }

        /// <summary>
        /// This is called after tests have ran. You can use this to stop any services or infrastructure started in StartUp.
        /// </summary>
        /// <returns></returns>
        public async Task Shutdown()
        {
            Debug.WriteLine("Shutdown()");
            foreach (var testableProject in TestableProjects)
            {
                if (testableProject is TestableBlazorWasm blazorProj)
                {
                    try { if (blazorProj.Page != null) await blazorProj.Page.CloseAsync().ConfigureAwait(false); } catch { }
                    try { if (blazorProj.BrowserContext != null) await blazorProj.BrowserContext.CloseAsync().ConfigureAwait(false); } catch { }
                    try { if (blazorProj.Browser != null) await blazorProj.Browser.CloseAsync().ConfigureAwait(false); } catch { }
                    await CloseRemoteShardsAsync().ConfigureAwait(false);
                    BrowserStackRemote.Stop();
                    try { blazorProj.Playwright?.Dispose(); } catch { }
                    try { if (blazorProj.Server != null) await blazorProj.Server.Stop().ConfigureAwait(false); } catch { }
                }
                else if (testableProject is TestableConsole consoleProj)
                {
                    // do any cleanup needed for console projects
                }
            }
        }
    }
}