// probe.mjs <angle> ...: loops whose flag starts at a constant and is only ever set to another one, in Chrome with ANGLE's D3D11 (FXC)
import { spawn } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const page = async () => {
    const out = { lines: [], hlsl: {} };
    const gl = document.createElement('canvas').getContext('webgl2');
    const info = gl.getExtension('WEBGL_debug_renderer_info'), dbg = gl.getExtension('WEBGL_debug_shaders');
    out.lines.push('renderer ' + gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) + ', debug shaders ' + !!dbg);
    // 64 numbers; the window compared with starts at 48
    const a = new Float32Array(64), count = 40; let seed = 7;
    for (let i = 0; i < 64; i++) { seed = (seed * 1103515245 + 12345) & 0x7fffffff; a[i] = (seed >> 16) % 2; }
    const tex = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, 64, 1, 0, gl.RED, gl.FLOAT, a);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    const buf = gl.createBuffer(); gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER, buf); gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, count * 4, gl.DYNAMIC_READ);
    const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x) + s); return x; };
    const fs = sh(gl.FRAGMENT_SHADER, '#version 300 es\nprecision highp float;out vec4 c;void main(){c=vec4(0);}');
    const run = (vs, n) => {
        const v = sh(gl.VERTEX_SHADER, vs), p = gl.createProgram(); gl.attachShader(p, v); gl.attachShader(p, fs);
        gl.transformFeedbackVaryings(p, ['r'], gl.INTERLEAVED_ATTRIBS); gl.linkProgram(p);
        if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) + vs);
        gl.useProgram(p); const u = (k, x) => { const l = gl.getUniformLocation(p, k); if (l) gl.uniform1i(l, x); };
        u('a', 0); u('n', n); u('u_loopLimit', 2147483647);
        gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, buf); gl.enable(gl.RASTERIZER_DISCARD); gl.beginTransformFeedback(gl.POINTS); gl.drawArrays(gl.POINTS, 0, count); gl.endTransformFeedback(); gl.disable(gl.RASTERIZER_DISCARD);
        const r = new Int32Array(count); gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, r);
        const text = dbg ? dbg.getTranslatedShaderSource(v) : ''; gl.deleteShader(v); gl.deleteProgram(p); return [r, text];
    };
    const zero = '(gl_VertexID >> 31)';
    let rs = 20261226; const rnd = n => { rs = (Math.imul(rs, 1664525) + 1013904223) | 0; return ((rs >>> 8) % n); }, pick = q => q[rnd(q.length)];
    const nan = '(!(((floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) || ((floatBitsToUint(y) & 0x7FFFFFFFu) > 0x7F800000u)) && (x == y))';
    const wrap = { int: s => `((${s}) | 0)`, uint: s => `((${s}) >>> 0)`, float: s => `Math.fround(${s})`, bool: s => `+!!(${s})` };
    const lit = (T, v) => T === 'int' ? `${v}` : T === 'uint' ? `${v >>> 0}u` : T === 'bool' ? (v ? 'true' : 'false') : Number.isInteger(v) ? `${v}.0` : `${v}`;
    const cond = (vars, T) => { const c = pick([['x == y', 'x === y'], ['x == y', 'x === y'], ['x != y', 'x !== y'], ['x < y', 'x < y'], ['x >= y', 'x >= y'], [nan, 'x === y'], ['!' + nan, '!(x === y)'], ['k == 1', 'k === 1'], 0, 1]);
        if (c === 0) { const v = pick(vars); return pick([[`${v} != ${lit(T, 0)}`, `${v} !== 0`], [`${v} == ${lit(T, 0)}`, `${v} === 0`]]); }
        if (c === 1) return pick([[`(x == y && y == 1.0)`, `(x === y && y === 1)`], [`(x == y || k == 2)`, `(x === y || k === 2)`]]);
        return c; };
    // [GLSL, JS, what it is: z zero, c other constant, a counted up, v the variable, d data]
    const expr = (vars, T) => { const v = pick(vars), k = rnd(10);
        if (k < 4) return [lit(T, 0), '0', 'z'];
        if (k < 6) { const c = T === 'bool' ? 1 : pick([1, -1, 7, 3]); return [lit(T, c), `${T === 'uint' ? c >>> 0 : c}`, 'c']; }
        if (k < 8 || k === 8 && T === 'bool') return [v, v, 'v', v];
        if (k === 8) return [`(${v} + ${lit(T, 1)})`, wrap[T](`${v} + 1`), 'a', v];
        return [T === 'bool' ? '(x == 1.0)' : `${T}(x)`, 'x', 'd']; };
    const statement = (vars, T) => { const v = pick(vars), k = rnd(12), c = cond(vars, T), e = expr(vars, T), q = `t${rnd(1e6)}_`, m = { v, parts: [e], and: false, other: false };
        const s = (g, j) => [g, j, m];
        if (k < 3) return s(`${T} ${q}; if (${c[0]}) { ${q} = ${v}; } else { ${q} = ${e[0]}; } ${v} = ${q};`, `${v} = ${c[1]} ? ${v} : ${e[1]};`);
        if (k < 5) return s(`${v} = ${c[0]} ? ${v} : ${e[0]};`, `${v} = ${c[1]} ? ${v} : ${e[1]};`);
        if (k < 6) return s(`${v} = ${c[0]} ? ${e[0]} : ${v};`, `${v} = ${c[1]} ? ${e[1]} : ${v};`);
        if (k < 7) return s(`if (${c[0]}) { ${v} = ${e[0]}; }`, `if (${c[1]}) ${v} = ${e[1]};`);
        if (k < 8) { const f = expr(vars, T); m.parts.push(f); return s(`${v} = ${c[0]} ? ${f[0]} : ${e[0]};`, `${v} = ${c[1]} ? ${f[1]} : ${e[1]};`); }
        if (k < 9 && T !== 'bool') { m.parts = [[0, 0, 'a', v]]; const o = pick(T === 'float' ? ['+', '*'] : ['+', '*', '<<']), w = o === '+' ? 1 : 2, g = o === '<<' ? `${v} << 1` : `${v} ${o} ${lit(T, w)}`; return s(`if (${c[0]}) { ${v} = ${g}; }`, `if (${c[1]}) ${v} = ${wrap[T](o === '*' && T !== 'float' ? `Math.imul(${v}, 2)` : `${v} ${o === '<<' ? '<< 1' : `${o} ${w}`}`)};`); }
        m.parts = []; m.other = true;
        if (T === 'bool') { const o = pick(['&&', '||']); m.and = o === '&&'; return s(`${v} = ${v} ${o} (${c[0]});`, `${v} = +(!!${v} ${o} (${c[1]}));`); }
        if (T !== 'float') { const o = pick(['&', '&', '|', '^']), z = lit(T, 0), n = lit(T, -1), w = pick([[`${T}(${c[0]})`, `+(${c[1]})`], [`(${c[0]} ? ${lit(T, 1)} : ${z})`, `+(${c[1]})`], [`${T}(-int(${c[0]}))`, `-(${c[1]})`], [`(${c[0]} ? ${n} : ${z})`, `-(${c[1]})`]]); m.and = o === '&'; return s(`${v} = ${v} ${o} ${w[0]};`, `${v} = ${wrap[T](`${v} ${o} ${w[1]}`)};`); }
        const f = pick(['min', 'max', '*']); m.mul = f === '*'; return f === '*' ? s(`${v} = ${v} * float(${c[0]});`, `${v} = Math.fround(${v} * +(${c[1]}));`) : s(`${v} = ${f}(${v}, float(${c[0]}));`, `${v} = Math.${f}(${v}, +(${c[1]}));`); };
    const hidden = (T, v) => T === 'int' ? `(${lit(T, v)} ^ ${zero})` : T === 'uint' ? `(${lit(T, v)} ^ uint${zero})` : T === 'bool' ? `(${lit(T, v)} && gl_VertexID >= 0)` : `uintBitsToFloat(floatBitsToUint(${lit(T, v)}) ^ uint${zero})`;
    let bad = 0, total = 0; const modes = ['none', 'rule'], wrongs = {}, shown = {}, hid = {}, byType = {}, t0 = performance.now(); for (const m of modes) wrongs[m] = shown[m] = hid[m] = 0;
    while (total < 8000 && performance.now() - t0 < 230000) {
        total++;
        const T = pick(['int', 'int', 'int', 'uint', 'float', 'bool']), vars = ['s', 'u', 'w'].slice(0, 1 + rnd(3)), starts = vars.map(() => T === 'bool' ? pick([1, 1, 0]) : pick(T === 'float' ? [1, 1, -1, 5, 0, 7, 1.5] : [1, 1, -1, 5, 0, 7])), inner = rnd(4) === 0, fixed = rnd(4) === 0, trips = pick([2, 3, 3, 5, 8]);
        const st = []; for (let i = 0, e = 1 + rnd(4); i < e; i++) st.push(statement(vars, T));
        if (rnd(4) === 0) { const c = cond(vars, T); st.splice(rnd(st.length + 1), 0, [`if (${c[0]}) { break; }`, `if (${c[1]}) break;`, null]); }
        // what reaches each variable over the loop, through copies of the others
        const parts = {}; for (const v of vars) parts[v] = new Set();
        for (const [, , m] of st) if (m) { for (const p of m.parts) if (!(p[2] === 'v' && p[3] === m.v)) parts[m.v].add(p[2] === 'a' && p[3] === m.v ? 'a' : 'x'); if (m.other) parts[m.v].add('x'); }
        const loop = rnd(2), num = (v, js) => T === 'float' ? js ? `(${v} * 2 | 0)` : `int(${v} * 2.0)` : js ? `(${v} | 0)` : `int(${v})`;
        const end = vars.map((v, i) => `(${num(v)} << ${i * 9})`).join(' ^ '), jsEnd = vars.map((v, i) => `(${num(v, 1)} << ${i * 9})`).join(' ^ ');
        const read = 'float x = texelFetch(a, ivec2(gl_VertexID + k, 0), 0).r; float y = texelFetch(a, ivec2(48 + k, 0), 0).r;', bodyG = st.map(q => q[0]).join('\n   '), bodyJ = st.map(q => q[1]).join(' ');
        const js = new Function('a', 'i', `let ${vars.map((v, j) => `${v} = ${T === 'uint' ? starts[j] >>> 0 : starts[j]}`).join(', ')}; for (let k = 0; k < ${trips}; k++) { ${inner ? 'for (let m = 0; m < 2; m++) { const x = a[i + k + m], y = a[48 + k];' : 'const x = a[i + k], y = a[48 + k];'} ${bodyJ} ${inner ? '}' : ''} } return (${jsEnd}) | 0;`);
        const want = []; for (let i = 0; i < count; i++) want.push(js(a, i));
        let any = false;
        for (const mode of modes) {
            const hide = (v, j) => starts[j] !== 0 && mode === 'rule' && parts[v].has('x');
            hid[mode] += vars.filter(hide).length;
            const decl = vars.map((v, j) => `${T} ${v} = ${hide(v, j) ? hidden(T, starts[j]) : lit(T, starts[j])};`).join(' ');
            const head = loop ? `for (int _l = 0; _l < u_loopLimit; _l++) {\n  if (!(k < ${fixed ? trips : 'n'})) { break; }` : `for (; k < ${fixed ? trips : 'n'}; ) {`;
            const core = inner ? `for (int m = 0; m < 2; m++) { float x = texelFetch(a, ivec2(gl_VertexID + k + m, 0), 0).r; float y = texelFetch(a, ivec2(48 + k, 0), 0).r;\n   ${bodyG}\n  }` : `${read}\n   ${bodyG}`;
            const vs = `#version 300 es\nprecision highp float; precision highp int; precision highp sampler2D;\nuniform sampler2D a; uniform int n; uniform int u_loopLimit; flat out int r;\nvoid main() {\n gl_Position = vec4(0.0); ${decl} int k = 0;\n ${head}\n  ${core}\n  k = k + 1;\n }\n r = ${end};\n}`;
            const [got] = run(vs, trips), wrong = want.filter((v, i) => v !== got[i]).length;
            if (wrong) { any = true; wrongs[mode]++; if (mode === 'none') byType[T] = (byType[T] || 0) + 1; if (mode !== 'none' && shown[mode]++ < 12) out.lines.push(`--- ${mode}: ${wrong} wrong, got ${[...got].slice(0, 8)} want ${want.slice(0, 8)} parts ${JSON.stringify(vars.map(v => [...parts[v]].join('')))}\n${vs.slice(vs.indexOf(' gl_Position = vec4(0.0);') + 26)}`); }
        }
        if (any) bad++;
    }
    out.lines.push(`programs ${total}, wrong: ${modes.map(m => `${m} ${wrongs[m]} (hidden ${hid[m]})`).join(', ')}; as they are by type ${JSON.stringify(byType)}; ${Math.round(performance.now() - t0)} ms`);
    out.lines.push(`${bad} of ${total} shapes wrong; error ${gl.getError()}`);
    return out;
};

const chrome = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
let port = 9390;
for (const angle of process.argv.slice(2)) {
    port++;
    const dir = mkdtempSync(join(tmpdir(), 'fxcloop-'));
    const p = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${dir}`, `--use-angle=${angle}`, '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--disable-gpu-shader-disk-cache', '--no-first-run', '--no-default-browser-check', '--enable-privileged-webgl-extension', 'about:blank'], { stdio: 'ignore' });
    let url;
    for (let i = 0; i < 80 && !url; i++) { try { url = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === 'page')?.webSocketDebuggerUrl; } catch { } if (!url) await new Promise(r => setTimeout(r, 250)); }
    const ws = new WebSocket(url); await new Promise(r => ws.onopen = r);
    const answer = new Promise(r => ws.onmessage = m => { const j = JSON.parse(m.data); if (j.id === 1) r(j); });
    ws.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression: `(${page})()`, returnByValue: true, awaitPromise: true } }));
    const r = await answer, v = r.result?.result?.value;
    console.log('## ' + angle); if (!v) console.log(JSON.stringify(r).slice(0, 3000)); else { for (const l of v.lines) console.log(l); for (const [k, t] of Object.entries(v.hlsl)) writeFileSync(`${angle}-${k}${k.endsWith('.glsl') ? '' : '.hlsl'}`, t); }
    ws.close(); p.kill();
}
process.exit(0);
