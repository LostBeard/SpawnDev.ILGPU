using Microsoft.Playwright;

namespace PlaywrightMultiTest
{
    public static class IPageExtensions
    {
        public static async Task WaitForConditionAsync(this IPage page, Func<Task<bool>> condition, int timeoutMs = 600_000)
        {
            // Each poll is bounded too: condition() is a page evaluation, and a page whose main thread never yields (a busy
            // loop) never answers it, so an unbounded await stalled the whole lane past this timeout (ML gate run 155 hung
            // 63 min, Tuvok 2026-12-15). At the deadline it throws, and the lane's page-replace path takes over.
            var deadline = DateTime.UtcNow.AddMilliseconds(timeoutMs);
            while (true)
            {
                var left = deadline - DateTime.UtcNow;
                if (left <= TimeSpan.Zero)
                    throw new TimeoutException("Condition was not met within the timeout.");
                var poll = condition();
                if (await Task.WhenAny(poll, Task.Delay(left)).ConfigureAwait(false) != poll)
                {
                    _ = poll.ContinueWith(t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted); // observed, not rethrown
                    throw new TimeoutException("Condition was not met within the timeout: the page stopped answering (its main thread never yields: a busy loop?).");
                }
                if (await poll.ConfigureAwait(false)) return;
                await Task.Delay(100).ConfigureAwait(false); // Polling interval
            }
        }
    }
}
