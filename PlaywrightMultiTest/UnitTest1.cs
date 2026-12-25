using Microsoft.Playwright;
using SpawnDev.UnitTesting;
using System.Diagnostics;

namespace PlaywrightMultiTest
{
    [Parallelizable(ParallelScope.Self)]
    [TestFixture]
    // Not a PageTest: that base class opens a page of its own in a second browser, which no test uses. On a PC whose graphics driver hung, that browser
    // never came up and the run stood still before its first test (2026-12-25, found by Seven).
    public class Tests
    {
        public static IEnumerable<TestCaseData> TestCases => ProjectRunner.Instance.TestCases;

        [OneTimeSetUp]
        public async Task StartApp()
        {
            await ProjectRunner.Instance.StartUp();
        }

        [Test, TestCaseSource(nameof(TestCases))]
        public async Task RunTest(ProjectTest test)
        {
            // Parallel path: the lane scheduler already ran this test in StartUp and
            // cached its outcome. Report it (keeps the NUnit trx + results JSON correct)
            // without re-running. Tests not in the cache (e.g. PMT-level integration
            // tests, or PMT_PARALLEL=off) fall through to the live path below.
            if (ProjectRunner.Instance.TryGetOutcome(test.Name, out var outcome))
            {
                TestResultsWriter.RecordResult(test.Name, outcome.Status, outcome.Message, outcome.DurationMs);
                if (outcome.Status == "Skip") Assert.Ignore(outcome.Message ?? "Skipped");
                if (outcome.Status == "Fail") Assert.Fail(outcome.Message ?? "Failed");
                return; // Pass
            }

            var sw = Stopwatch.StartNew();
            try
            {
                if (test.Project is TestableBlazorWasm blazorProj)
                {
                    try { await test.TestFunc(blazorProj.Page); }
                    finally
                    {
                        // a test that overran (still running in the page) or killed the page's runtime gets a fresh page, so
                        // the next test does not start beside it (the scheduler's lane loop does the same)
                        if (test.PageRuntimeDead)
                            await ProjectRunner.Instance.RecyclePageAsync(blazorProj);
                    }
                    if (test.Result == TestResult.Unsupported)
                    {
                        sw.Stop();
                        TestResultsWriter.RecordResult(test.Name, "Skip", test.ResultMessage, sw.Elapsed.TotalMilliseconds);
                        Assert.Ignore(test.ResultMessage!);
                    }
                }
                else if (test.Project is TestableConsole)
                {
                    await test.TestFunc(null!);
                    if (test.Result == TestResult.Unsupported)
                    {
                        sw.Stop();
                        TestResultsWriter.RecordResult(test.Name, "Skip", test.ResultMessage, sw.Elapsed.TotalMilliseconds);
                        Assert.Ignore(test.ResultMessage!);
                    }
                }
                sw.Stop();
                TestResultsWriter.RecordResult(test.Name, "Pass", null, sw.Elapsed.TotalMilliseconds);
            }
            // NOT ResultStateException: Assert.Ignore above throws IgnoreException (one), and the skip it reports was
            // already recorded; catching it here recorded every live-path skip a second time, as "Fail", in
            // _ilgpudump/playwright-*.json (NUnit's own totals were right). Geordi, 2026-11-22.
            catch (Exception ex) when (ex is not ResultStateException)
            {
                sw.Stop();
                TestResultsWriter.RecordResult(test.Name, "Fail", ex.Message, sw.Elapsed.TotalMilliseconds);
                throw;
            }
        }

        [OneTimeTearDown]
        public async Task StopApp()
        {
            TestResultsWriter.WriteFinalSummary();
            await ProjectRunner.Instance.Shutdown();
        }
    }
}
