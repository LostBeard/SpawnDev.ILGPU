// node tint_chrome.js <playwright package> <folder of .wgsl files>... [--than <folder of the last release>]
// Chrome's own check (Tint) of every shader: naga accepts what Tint refuses, above all a barrier outside uniform control flow.
// Only makes the shader modules, no pipelines, so nothing runs on the GPU.
// --than: a shader that is refused in that folder, too, is listed and does not count. CHROME_ARGS: more arguments for Chrome.
// --refused: names of kernels, separated by commas, which Chrome has to refuse (their tests leave WebGPU out).
const r = process.argv.indexOf('--refused'), refused = r > 0 ? process.argv.splice(r, 2)[1].split(',') : [];
const at = process.argv.indexOf('--than'), than = at > 0 ? process.argv.splice(at, 2)[1] : null, before = new Set(refused.map(n => n + '.wgsl'));
const fs = require('fs'), path = require('path'), http = require('http'), { chromium } = require(process.argv[2]);
(async () => {
  const server = http.createServer((q, r) => { r.setHeader('content-type', 'text/html'); r.end('<title>tint</title>'); }).listen(0, '127.0.0.1');
  await new Promise(ok => server.on('listening', ok));
  const browser = await chromium.launch({ channel: 'chrome', headless: false, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--window-size=500,300', ...(process.env.CHROME_ARGS || '').split(' ').filter(x => x)] });
  let bad = 0;
  try {
    const page = await browser.newPage(); page.setDefaultTimeout(0);
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const features = await page.evaluate(async () => {
      const adapter = await navigator.gpu.requestAdapter() || await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }), has = ['shader-f16', 'subgroups'].filter(f => adapter.features.has(f));
      globalThis.device = await adapter.requestDevice({ requiredFeatures: has });
      return has;
    });
    console.log('Chrome', browser.version(), 'features', features.join(' ') || 'none');
    for (const dir of [...(than ? [than] : []), ...process.argv.slice(3)]) {
      const files = fs.readdirSync(dir).filter(f => f.endsWith('.wgsl')); let ok = 0; const failed = [];
      for (let i = 0; i < files.length; i += 25) {
        const part = files.slice(i, i + 25).map(f => [f, fs.readFileSync(path.join(dir, f), 'utf8')]);
        for (const [name, error] of await page.evaluate(part => Promise.all(part.map(async ([name, code]) => {
          device.pushErrorScope('validation');
          const info = await device.createShaderModule({ code }).getCompilationInfo(), e = info.messages.find(m => m.type == 'error');
          await device.popErrorScope();
          return [name, e ? `line ${e.lineNum}: ${e.message}` : ''];
        })), part)) if (error) { failed.push(`  ${name}: ${before.has(name) ? '(known) ' : ''}${error.replace(/\s+/g, ' ').slice(0, 260)}`); if (dir === than) before.add(name); else if (!before.has(name)) bad++; } else ok++;
      }
      console.log(`${dir}: ${ok} of ${files.length} accepted`); if (failed.length) console.log(failed.slice(0, 40).join('\n'));
    }
  } finally { await browser.close(); server.close(); }
  process.exit(bad ? 1 : 0);
})().catch(e => { console.log('FAILED', e.message.slice(0, 400)); process.exit(2); });
