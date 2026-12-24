// node run_shaders.js <folder> [all]: runs the *.wgsl and *.glsl of the control flow kernels in Node and compares them with expected.json.
// It knows the statements these kernels use and stops at any other. `let` keeps WGSL's block scope, so a value used outside its block
// is an error here as well. A loop with more than 5000 turns counts as endless (the kernels' loops have at most 4).
// It names the first 20 failures of each language (`all`: every one).
// Exit code 1: a wrong result, an endless loop, an unknown statement, or a block that stands in a shader more than once.
const fs = require('fs'), path = require('path');
const dir = process.argv[2], expected = JSON.parse(fs.readFileSync(path.join(dir, 'expected.json')));
const D = Int32Array.from(expected.data), N = expected.n;

const wgsl = (() => {
  function expr(e) {
    e = e.trim(); let m;
    if ((m = e.match(/^i32\((-?\d+)\)$/))) return `${m[1]}`;
    if ((m = e.match(/^i32\(bitcast<i32>\((\w+)\)\)$/))) return `(${m[1]}|0)`;
    if ((m = e.match(/^bitcast<i32>\(bitcast<u32>\((\w+)\) << u32\((\w+)\)\)$/))) return `(${m[1]} << ${m[2]})`;
    if ((m = e.match(/^(\w+) >> u32\((\w+)\)$/))) return `(${m[1]} >> ${m[2]})`;
    if ((m = e.match(/^(\w+) ([-+&|^]) (\w+)$/))) return `((${m[1]} ${m[2]} ${m[3]}))`;
    if ((m = e.match(/^(\w+) \* (\w+)$/))) return `Math.imul(${m[1]}, ${m[2]})`;
    if ((m = e.match(/^(\w+) (==|!=|<=|>=|<|>) (\w+)$/))) return `(${m[1]} ${m[2]} ${m[3]})`;
    if ((m = e.match(/^&param1\[\(i32\(_sp_\d\) \+ (\w+)\)\]$/))) return `[D, ${m[1]}]`;
    if ((m = e.match(/^&param2\[\(i32\(_sp_\d\) \+ (\w+)\)\]$/))) return `[O, ${m[1]}]`;
    if ((m = e.match(/^param1\[\(i32\(_sp_\d\) \+ (\w+)\)\]$/))) return `at([D, ${m[1]}])`;
    if ((m = e.match(/^(&?)param1\[\(i32\(_sp_\d\) \+ \(\((\w+)\) \+ \((\w+)\)\)\)\]$/))) return m[1] ? `[D, ${m[2]} + ${m[3]}]` : `at([D, ${m[2]} + ${m[3]}])`;
    if ((m = e.match(/^([A-Z]\w+)\(([^()]*)\)$/))) return `${m[1]}(${m[2]})`;
    if ((m = e.match(/^([A-Z]\w+)\((.*)\)$/))) return `${m[1]}(${m[2].split(', ').map(a => /_sp_|i32\(0\)/.test(a) ? '0' : a).join(', ')})`;
    if ((m = e.match(/^\*(\w+)$/))) return `at(${m[1]})`;
    if ((m = e.match(/^(!?)(\w+)$/)) || (m = e.match(/^(-|~)(\w+)$/))) return e;
    if ((m = e.match(/^select\((\w+), (\w+), (\w+)\)$/))) return `(${m[3]} ? ${m[2]} : ${m[1]})`;
    if (/^!\(\w+( \|\| \w+)+\)$/.test(e)) return e;     // the flag of a loop's first exit: none of the others
    throw new Error('expression: ' + e);
  }
  function translate(src) {
    let js = '';   // helper functions, before or after main
    for (const f of src.matchAll(/^fn ([A-Z]\w+)\(([^)]*)\)[^{]*\{\r?\n([\s\S]*?)^\}/gm))
      js += `function ${f[1]}(${f[2].split(',').map(a => a.split(':')[0].trim()).join(', ')}) {\n${body('\n' + f[3] + '}\n')}\n throw new Error('no return'); }\n`;
    const main = src.slice(src.indexOf('fn main('));
    return js + body(main.slice(0, main.search(/^\}/m) + 2));
  }
  function body(text) {
    const lines = text.split('\n').slice(1), out = [], open = []; let loop = 0;
    for (let l of lines) {
      l = l.trim(); let m;
      if ((m = l.match(/^default: \{ (break|return)(?: i32\(\))?; \}$/))) { out.push(`default: ${m[1] == 'break' ? 'break' : "throw new Error('no such block')"};`); continue; }
      if (l == 'if (current_block == -1) { break; }') { out.push('if (current_block === -1) break;'); continue; }
      if (!l.startsWith('//')) {   // a WGSL case does not fall through
        if (l == '}' && open.pop() == 'case') { out.push('break; }'); continue; }
        if (l.endsWith('{') && !l.startsWith('}')) open.push(/^(case|default)/.test(l) ? 'case' : 'other');
        if ((m = l.match(/^switch \((\w+)\) \{$/)) || /^(case [\d, ]+:|default:?) \{$/.test(l)) { out.push(l.replace(/^default \{/, 'default: {').replace(/^case ([\d, ]+):/, (_, n) => n.split(',').map(x => `case ${x.trim()}:`).join(' '))); continue; }
      }
      if (!l || l.startsWith('//') || /_ep_|_ilgpu_|_sp_\d : u32 =|= &param\d;$/.test(l)) continue;
      if ((m = l.match(/^var (\w+) : i32 = i32\(local_index/))) { out.push(`let ${m[1]} = I;`); continue; }
      if ((m = l.match(/^(?:let|var) (\w+) : (i32|bool|u32) = (.*);$/))) { out.push(`let ${m[1]} = ${cast(m[2], expr(m[3]))};`); continue; }
      if ((m = l.match(/^let (\w+) = (.*);$/))) { out.push(`const ${m[1]} = ${expr(m[2])};`); continue; }
      if ((m = l.match(/^var (\w+) : (i32|bool);$/))) { out.push(`let ${m[1]} = ${m[2] == 'bool' ? 'false' : 0};`); continue; }
      if (l == 'loop {') { out.push(`let lc${++loop} = 0; while (true) { if (++lc${loop} > 5000) throw new Error('endless loop');`); continue; }
      if (/^(workgroup|storage)Barrier\(\);$/.test(l)) continue;   // in front of everything else (offline.py)
      if (l == 'return i32();') { out.push("throw new Error('the end of the function');"); continue; }
      if ((m = l.match(/^return (.+);$/))) { out.push(`return ${expr(m[1])};`); continue; }
      if (/^(break|continue|return);$/.test(l) || l == '}' || l == '} else {') { out.push(l == 'return;' ? 'return;' : l); continue; }
      if ((m = l.match(/^(\} else )?if \((.*)\) \{$/))) { out.push(`${m[1] || ''}if (${expr(m[2])}) {`); continue; }
      if ((m = l.match(/^param2\[\(i32\(_sp_\d\) \+ (\w+)\)\] = (\w+);$/))) { out.push(`put([O, ${m[1]}], ${m[2]});`); continue; }
      if ((m = l.match(/^\*(\w+) = (\w+);$/))) { out.push(`put(${m[1]}, ${m[2]});`); continue; }
      if ((m = l.match(/^(\w+) = (.*);$/))) { const e = expr(m[2]); out.push(`${m[1]} = ${/^!?\(\w+ ([=!<>]|\|\|)/.test(e) || /^(true|false|!?\w+)$/.test(e) ? e : `(${e})|0`};`); continue; }
      throw new Error('statement: ' + l);
    }
    while (out.length && out[out.length - 1] !== '}') out.pop();
    out.pop();   // the end of main
    return out.join('\n');
  }
  const cast = (t, e) => t == 'i32' && !/^\w+$/.test(e) ? `(${e})|0` : e;
  return translate;
})();

const glsl = (() => {
  function expr(e) {
    e = e.trim(); let m;
    if ((m = e.match(/^int\((-?\w+)\)$/))) return m[1];
    if (/^fn_\w+\([\w, ]*\)$/.test(e)) return e;
    if ((m = e.match(/^int\(uint\((\w+)\) << uint\((\w+)\)\)$/))) return `(${m[1]} << ${m[2]})`;
    if ((m = e.match(/^int\(texelFetch\(u_param1, ivec2\(\((?:int\()?(\w+)\)? \+ u_param1_offset\)/))) return `at(${m[1]})`;
    if ((m = e.match(/^(\w+) \* (\w+)$/))) return `Math.imul(${m[1]}, ${m[2]})`;
    if ((m = e.match(/^(\w+) (>>|\+|-|&|\||\^) (\w+)$/))) return `((${m[1]} ${m[2]} ${m[3]})|0)`;
    if ((m = e.match(/^(\w+) (==|!=|<=|>=|<|>|&&|\|\||\^\^) (\w+)$/))) return `(${m[1]} ${m[2]} ${m[3]})`;
    if ((m = e.match(/^!?\(?(\w+)\)?$/)) || (m = e.match(/^[-~](\w+)$/))) return e;
    if ((m = e.match(/^\(?(\w+) \? (\w+) : (\w+)\)?$/))) return `(${m[1]} ? ${m[2]} : ${m[3]})`;
    if (/^!\(\w+( \|\| \w+)+\)$/.test(e)) return e;     // the flag of a loop's first exit: none of the others
    throw new Error('expression: ' + e);
  }
  function translate(src) {
    src = src.replace(/\r/g, ''); let js = '';
    for (const f of src.matchAll(/^int (fn_\w+)\(([^)]*)\) \{\n([\s\S]*?)^\}/gm))
      js += `function ${f[1]}(${f[2].split(',').map(a => a.trim().split(' ').pop()).join(', ')}) {\n${body('main\n' + f[3] + '}\n')}\n throw new Error('no return'); }\n`;
    return js + body(src.slice(src.indexOf('void main()')));
  }
  function body(text) {
    const out = [], bools = new Set();
    for (let l of text.split(/\r?\n/).slice(1)) {
      l = l.replace(/\/\/.*$/, '').trim(); let m;
      if (!l || /^(gl_Position|_sad_|_ss_|_sv_|int _s)/.test(l) || /^tf_out_\d = texelFetch/.test(l)) continue;
      if (/^int _idx/.test(l)) { out.push('let _idx = I;'); continue; }
      if ((m = l.match(/^return (\w+);$/))) { out.push(l); continue; }
      if ((m = l.match(/^(int|bool) (\w+)(?: = (.*))?;$/))) { if (m[1] == 'bool') bools.add(m[2]); out.push(`let ${m[2]} = ${m[3] ? expr(m[3]) : 0};`); continue; }
      if ((m = l.match(/^for \(int (\w+) = 0; \w+ < u_loopLimit; \w+\+\+\) \{$/))) { out.push(`for (let ${m[1]} = 0; ; ${m[1]}++) { if (${m[1]} > 5000) throw new Error('endless loop');`); continue; }
      if (/^(break|continue|return);$/.test(l) || l == '}' || l == '} else {') { out.push(l); continue; }
      if ((m = l.match(/^(\} else )?if \((.*)\) \{$/))) { out.push(`${m[1] || ''}if (${expr(m[2])}) {`); continue; }
      if ((m = l.match(/^tf_out_\d = (\w+);$/))) { out.push(`O[I] = ${m[1]};`); continue; }
      if ((m = l.match(/^(\w+) = (.*);$/))) { out.push(`${m[1]} = ${expr(m[2])};`); continue; }
      throw new Error('statement: ' + l);
    }
    while (out.length && out[out.length - 1] !== '}') out.pop();
    out.pop(); return out.join('\n');
  }
  return translate;
})();

let failed = 0;
for (const language of ['wgsl', 'glsl']) {
  let right = 0, wrong = 0, lines = 0, copies = 0;
  for (const file of fs.readdirSync(dir).filter(f => f.endsWith('.' + language))) {
    const name = file.slice(0, -5), source = fs.readFileSync(path.join(dir, file), 'utf8'), O = new Int32Array(N), want = expected.results[name];
    lines += source.slice(source.indexOf(language == 'wgsl' ? 'fn main(' : 'void main')).split('\n').length;
    const load = p => { const [a, i] = language == 'wgsl' ? p : [D, p]; if (!(i >= 0 && i < a.length)) throw new Error('index ' + i); return a[i]; };
    const store = (p, v) => { p[0][p[1]] = v; };
    try {
      const run = new Function('D', 'O', 'I', 'at', 'put', '"use strict";\n' + (language == 'wgsl' ? wgsl : glsl)(source));
      for (let i = 0; i < N; i++) {
        run(D, O, i, load, store);
        if (O[i] !== want[i]) throw new Error(`o[${i}] = ${O[i]}, expected ${want[i]}`);
      }
      right++;
    } catch (e) { if (++wrong <= 20 || process.argv[3] == 'all') console.log(`${file}: ${e.message.slice(0, 200)}`); }
    // each block's own constant: 1000003 + seed * 1009 + block * 7
    const seed = +(name.match(/^FlowKernel(\d+)$/) || [])[1], count = {};
    if (seed) for (const [, x] of source.matchAll(/i(?:32|nt)\((\d{7,9})\)/g)) if (x != 19349663 && x != 73856093 && (x - 1000003 - seed * 1009) % 7 == 0 && x - 1000003 - seed * 1009 < 1009) count[x] = (count[x] || 0) + 1;
    const more = Object.entries(count).filter(([, c]) => c > 1);
    if (more.length && (++copies <= 5 || process.argv[3] == 'all')) console.log(`${file}: written more than once: ${more.map(([x, c]) => `${x} x${c}`).join(', ')}`);
  }
  console.log(`${language}: ${right} right, ${wrong} wrong, ${copies} with a block written more than once, ${lines} lines in main`);
  failed += wrong + copies;
}
process.exit(failed ? 1 : 0);
