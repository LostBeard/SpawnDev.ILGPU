using SpawnDev.SpawnJS;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.NodeTests;

// SpawnJS test host for the SpawnDev.ILGPU kernel suite, run headless under Node with a real WebGPU
// adapter supplied by Google Dawn through npm `webgpu` (see main.mjs). No Blazor, no browser, no Playwright.
Console.WriteLine("SpawnDev.ILGPU.NodeTests starting");

var JS = SpawnJSRuntime.Instance;
JS.Verbose = false;

var gpuPresent = JS.Get<string?>("navigator?.gpu?.constructor?.name");
Console.WriteLine($"HOST: navigator.gpu={gpuPresent ?? "(absent)"}");

// --f64guard=auto|on|off: WebGPUBackendOptions.F64ErrorTermGuard for this run (an argument: a .NET WebAssembly app does
// not see the Node process environment)
if (args.FirstOrDefault(a => a.StartsWith("--f64guard=")) is { } guardArg)
    WebGPUTests.F64GuardForThisRun = Enum.Parse<SpawnDev.ILGPU.WebGPU.Backend.F64ErrorTermGuard>(guardArg["--f64guard=".Length..], ignoreCase: true);

// --f64=dekker|ozaki|ieee: how doubles are emulated in this run (Dekker is the library's default, Ozaki this suite's)
if (args.FirstOrDefault(a => a.StartsWith("--f64=")) is { } f64Arg)
    WebGPUTests.F64ModeForThisRun = Enum.Parse<SpawnDev.ILGPU.F64EmulationMode>(f64Arg["--f64=".Length..], ignoreCase: true);
Console.WriteLine($"HOST: emulated doubles: {WebGPUTests.F64ModeForThisRun}");

var runner = new UnitTestRunner();
runner.SetTestTypes(new[] { typeof(WebGPUTests) });
// `node main.mjs <text>[,<text>...]`: only the tests whose name contains one of these
var filter = args.FirstOrDefault(a => !a.StartsWith("--"));

Console.WriteLine($"READY: {runner.Tests.Count} tests{(filter != null ? $" (filter '{filter}')" : "")}");

// Stream each result the instant it lands. The runner fires TestStatusChanged as tests complete; we
// print any test that has a result we have not printed yet, and flush, so the log shows live progress
// and a hang points at the NEXT test after the last printed line rather than blackholing the whole run.
var printed = new HashSet<UnitTest>();
int pass = 0, fail = 0, skip = 0;

void Drain()
{
    foreach (var t in runner.Tests)
    {
        if (t.Result == TestResult.None || !printed.Add(t)) continue;
        var result = t.Result switch
        {
            TestResult.Success => "Success",
            TestResult.Error => "Failed",
            TestResult.Unsupported => "Skipped",
            _ => t.Result.ToString(),
        };
        if (t.Result == TestResult.Success) pass++;
        else if (t.Result == TestResult.Error) fail++;
        else skip++;
        var detail = t.Result == TestResult.Error ? t.Error : t.ResultText;
        Console.WriteLine($"TEST: {t.TestName}|{result}|{t.Duration:F0}|{detail}");
        Console.Out.Flush();
    }
}

runner.TestStatusChanged += Drain;
// --skip=<name>[,<name>...]: leave out tests whose name contains one of these (e.g. one a binding cannot compile). An
// argument, not an environment variable: a .NET WebAssembly app does not see the Node process environment.
var skipList = (args.FirstOrDefault(a => a.StartsWith("--skip=")) is { } skipArg ? skipArg["--skip=".Length..] : "").Split(',', StringSplitOptions.RemoveEmptyEntries);
// The filter as in PlaywrightMultiTest: a term with ! in front leaves tests out, "!_Report" is everything but the measurements
var terms = (filter ?? "").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
var wanted = terms.Where(term => term[0] != '!').ToArray();
skipList = skipList.Concat(terms.Where(term => term[0] == '!' && term.Length > 1).Select(term => term[1..])).ToArray();
if (wanted.Length > 0 || skipList.Length > 0)
{
    foreach (var t in runner.Tests.Where(t => (wanted.Length == 0 || wanted.Any(f => t.TestName.Contains(f, StringComparison.OrdinalIgnoreCase)))
                                              && !skipList.Any(s => t.TestName.Contains(s, StringComparison.OrdinalIgnoreCase))).ToList())
        await runner.RunTest(t);
    if (skipList.Length > 0) Console.WriteLine($"LEFT OUT: {string.Join(", ", skipList)}");
}
else await runner.RunTests();
Drain();   // catch any final transitions the event missed
Console.WriteLine($"RESULTS: Failed: {fail} Passed: {pass} Skipped: {skip} Ran: {pass + fail + skip}");
Console.Out.Flush();
