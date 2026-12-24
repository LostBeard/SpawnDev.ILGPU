// node glsl_chrome.js <playwright package> <folder of .glsl files>... [--than <folder of the last release>: what is refused there, too, does not count]
// Compiles every vertex shader (Screen --webgl) in the installed Chrome: ANGLE's check of what the WebGL backend writes, such as an
// undeclared or doubly declared variable. Compiles only, links and runs nothing: the driver's own compiler is not asked.
const at = process.argv.indexOf('--than'), than = at > 0 ? process.argv.splice(at, 2)[1] : null, before = new Set();
const fs = require('fs'), path = require('path'), { chromium } = require(process.argv[2]);
const LIMIT = 1 << 20;
let browser, page;
const open = async () => {
  if (browser) await browser.close().catch(() => { });
  browser = await chromium.launch({ channel: 'chrome', headless: false, args: ['--ignore-gpu-blocklist', '--window-size=500,300'] });
  page = await browser.newPage(); page.setDefaultTimeout(0);
  return await page.evaluate(() => {
    globalThis.gl = document.createElement('canvas').getContext('webgl2');
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : 'WebGL2';
  });
};
const compile = part => page.evaluate(part => part.map(([name, code]) => {
  const shader = gl.createShader(gl.VERTEX_SHADER);
  gl.shaderSource(shader, code); gl.compileShader(shader);
  const error = gl.isContextLost() ? 'context lost' : gl.getShaderParameter(shader, gl.COMPILE_STATUS) ? '' : gl.getShaderInfoLog(shader) || 'no message';
  gl.deleteShader(shader);
  return [name, error];
}), part);
(async () => {
  let bad = 0;
  const renderer = await open();
  console.log('Chrome', browser.version(), renderer);
  for (const dir of [...(than ? [than] : []), ...process.argv.slice(3)]) {
    // a shader of megabytes takes Chrome minutes, one of 30 MB all its memory: no kernel to run on WebGL
    const all = fs.readdirSync(dir).filter(f => f.endsWith('.glsl')), files = all.filter(f => fs.statSync(path.join(dir, f)).size <= LIMIT);
    let ok = 0, restarts = 0; const failed = [];
    for (let i = 0; i < files.length; i += 25) {
      const part = files.slice(i, i + 25).map(f => [f, fs.readFileSync(path.join(dir, f), 'utf8')]);
      let results;
      try { results = await compile(part); }
      catch {
        // the page is gone (out of memory, or a shader that ends the compiler): one by one in a new browser each time it happens
        results = [];
        restarts++; await open();
        for (const one of part) {
          try { results.push(...await compile([one])); }
          catch (e) { results.push([one[0], `ENDS THE PAGE (${(one[1].length / 1024).toFixed(0)} KB): ${e.message}`]); await open(); }
        }
      }
      if (results.some(([, error]) => error == 'context lost')) await open();
      for (const [name, error] of results) if (error) { failed.push(`  ${name}: ${before.has(name) ? '(as before) ' : ''}${error.replace(/\s+/g, ' ').slice(0, 260)}`); if (dir === than) before.add(name); else if (!before.has(name)) bad++; } else ok++;
    }
    console.log(`${dir}: ${ok} of ${files.length} accepted${all.length > files.length ? `, ${all.length - files.length} not tried (over 1 MB)` : ''}${restarts ? `, ${restarts} times in a new browser after the page ended` : ''}`);
    if (failed.length) console.log(failed.slice(0, 40).join('\n'));
  }
  await browser.close();
  process.exit(bad ? 1 : 0);
})().catch(async e => { console.log('FAILED', e.message.slice(0, 400)); if (browser) await browser.close().catch(() => { }); process.exit(2); });
