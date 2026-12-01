// GpuTraceEngine: copy of gpu.js (GpuEngine) that also records every checkpoint of PROTOCOL.md,
// bit-identical to TraceEngine.forwardTrace. Ops are the same as GpuEngine; checkpoint markers
// ['ck', buffer, kind, layer, n] are inserted in the op list right after the op producing each value.
// WebGPU engine for the samebits spec (llama and qwen2 architectures).
// Every floating-point operation goes through h(), the anti-fusion barrier: the GPU
// compiler can neither fuse (FMA contraction) nor reorder. Token embedding runs on
// the CPU (embedRow), with the same arithmetic.
import { EXPC, LOG2E, LN2, ropeTables, fr, embedRow } from './engine.js';

const COMMON = `
@group(0) @binding(9) var<storage, read> Z: array<u32>;
fn h(v: f32) -> f32 { return bitcast<f32>(bitcast<u32>(v) ^ Z[0]); }
fn pexp(x0: f32) -> f32 {
  let x = min(max(x0, -80.0), 80.0);
  let t = h(x * ${LOG2E}); let n = floor(h(t + 0.5)); let r = h(x - h(n * ${LN2}));
  var p = ${EXPC[6]}; p = h(h(p * r) + ${EXPC[5]}); p = h(h(p * r) + ${EXPC[4]}); p = h(h(p * r) + ${EXPC[3]});
  p = h(h(p * r) + ${EXPC[2]}); p = h(h(p * r) + ${EXPC[1]}); p = h(h(p * r) + ${EXPC[0]});
  return h(p * bitcast<f32>(u32(i32(n) + 127) << 23u));
}
fn recip(a: f32) -> f32 { var r = bitcast<f32>(0x7ef311c3u - bitcast<u32>(a)); for (var i = 0; i < 4; i++) { var e = h(a * r); e = h(2.0 - e); r = h(r * e); } return r; }
fn rsqrt(a: f32) -> f32 { var y = bitcast<f32>(0x5f3759dfu - (bitcast<u32>(a) >> 1u)); let ha = h(0.5 * a);
  for (var i = 0; i < 4; i++) { var t = h(ha * y); t = h(t * y); t = h(1.5 - t); y = h(y * t); } return y; }
fn sb(w: u32, j: u32) -> f32 { return f32(bitcast<i32>(w << (24u - 8u * j)) >> 24u); }
struct P { pos: u32, token: u32, a: u32, b: u32 }
`;

const K = {
  matvec: (cols, row0, bias) => COMMON + `
@group(0) @binding(0) var<storage, read> Q: array<u32>; @group(0) @binding(1) var<storage, read> D: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>; @group(0) @binding(3) var<storage, read_write> Y: array<f32>;
${bias ? '@group(0) @binding(4) var<storage, read> B: array<f32>;' : ''}
var<workgroup> s: array<f32, 64>;
@compute @workgroup_size(64) fn main(@builtin(local_invocation_id) li: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let r = wid.x; let l = li.x; let qo = r * ${cols}u; let dof = r * ${cols / 32}u; var acc = 0.0;
  for (var k = l; k < ${cols}u; k += 64u) { let e = qo + k; let w = h(sb(Q[e / 4u], e % 4u) * D[dof + k / 32u]); acc = h(acc + h(w * X[k])); }
  s[l] = acc; workgroupBarrier();
  for (var st = 32u; st >= 1u; st = st >> 1u) { if (l < st) { s[l] = h(s[l] + s[l + st]); } workgroupBarrier(); }
  if (l == 0u) { Y[r + ${row0}u] = ${bias ? 'h(s[0] + B[r])' : 's[0]'}; } }`,
  rmsnorm: (n, invN, eps) => COMMON + `
@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
var<workgroup> s: array<f32, 64>; var<workgroup> inv: f32;
@compute @workgroup_size(64) fn main(@builtin(local_invocation_id) li: vec3u) {
  let l = li.x; var acc = 0.0;
  for (var k = l; k < ${n}u; k += 64u) { acc = h(acc + h(X[k] * X[k])); }
  s[l] = acc; workgroupBarrier();
  for (var st = 32u; st >= 1u; st = st >> 1u) { if (l < st) { s[l] = h(s[l] + s[l + st]); } workgroupBarrier(); }
  if (l == 0u) { inv = rsqrt(h(h(s[0] * ${invN}) + ${eps})); } workgroupBarrier();
  let iv = inv;
  for (var k = l; k < ${n}u; k += 64u) { Y[k] = h(h(X[k] * iv) * W[k]); } }`,
  rope: (nh, neox) => COMMON + `
@group(0) @binding(0) var<storage, read_write> V: array<f32>; @group(0) @binding(1) var<storage, read> CO: array<f32>;
@group(0) @binding(2) var<storage, read> SI: array<f32>; @group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) g: vec3u) {
  let idx = g.x; if (idx >= ${nh * 32}u) { return; } let hh = idx / 32u; let i = idx % 32u;
  let a0 = ${neox ? 'hh * 64u + i' : 'hh * 64u + 2u * i'}; let a1 = ${neox ? 'a0 + 32u' : 'a0 + 1u'};
  let x0 = V[a0]; let x1 = V[a1]; let co = CO[p.pos * 32u + i]; let si = SI[p.pos * 32u + i];
  V[a0] = h(h(x0 * co) - h(x1 * si)); V[a1] = h(h(x0 * si) + h(x1 * co)); }`,
  store: (kvd) => `struct P { pos: u32, token: u32, a: u32, b: u32 }
@group(0) @binding(0) var<storage, read> S: array<f32>; @group(0) @binding(1) var<storage, read_write> C: array<f32>; @group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) { let i = g.x; if (i >= ${kvd}u) { return; } C[p.pos * ${kvd}u + i] = S[i]; }`,
  attn: (maxPos, grp, kvd) => COMMON + `
@group(0) @binding(0) var<storage, read> Q: array<f32>; @group(0) @binding(1) var<storage, read> KC: array<f32>;
@group(0) @binding(2) var<storage, read> VC: array<f32>; @group(0) @binding(4) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> sc: array<f32, ${maxPos}>; var<workgroup> red: f32;
@compute @workgroup_size(64) fn main(@builtin(local_invocation_id) li: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let hd = wid.x; let kh = hd / ${grp}u; let l = li.x; let pos = p.pos; let qo = hd * 64u;
  for (var t = l; t <= pos; t += 64u) { var acc = 0.0; let ko = t * ${kvd}u + kh * 64u;
    for (var j = 0u; j < 64u; j++) { acc = h(acc + h(Q[qo + j] * KC[ko + j])); } sc[t] = h(acc * 0.125); }
  workgroupBarrier();
  if (l == 0u) { var mx = sc[0]; for (var t = 1u; t <= pos; t++) { mx = max(mx, sc[t]); }
    var sum = 0.0; for (var t = 0u; t <= pos; t++) { let e = pexp(h(sc[t] - mx)); sc[t] = e; sum = h(sum + e); }
    red = recip(sum); }
  workgroupBarrier();
  let iv = red;
  for (var t = l; t <= pos; t += 64u) { sc[t] = h(sc[t] * iv); }
  workgroupBarrier();
  var acc = 0.0; for (var t = 0u; t <= pos; t++) { acc = h(acc + h(sc[t] * VC[t * ${kvd}u + kh * 64u + l])); }
  O[qo + l] = acc; }`,
  silu: (n) => COMMON + `
@group(0) @binding(0) var<storage, read> G: array<f32>; @group(0) @binding(1) var<storage, read> U: array<f32>; @group(0) @binding(2) var<storage, read_write> A: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) { let i = g.x; if (i >= ${n}u) { return; }
  let x = G[i]; let e = pexp(-x); let sg = h(x * recip(h(1.0 + e))); A[i] = h(sg * U[i]); }`,
  add: (n) => COMMON + `
@group(0) @binding(0) var<storage, read_write> X: array<f32>; @group(0) @binding(1) var<storage, read> Yv: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) { let i = g.x; if (i >= ${n}u) { return; } X[i] = h(X[i] + Yv[i]); }`,
};

const CHUNK = 65472; // rows per dispatch: < 65,535 workgroups, and 256-byte aligned offsets

export class GpuTraceEngine {
  static async create(device, model, maxPos = 256, onProgress = () => {}) { const e = new GpuTraceEngine(); await e.init(device, model, maxPos, onProgress); return e; }
  async init(device, model, maxPos, onProgress) {
    this.dev = device; this.m = model; this.maxPos = maxPos; const c = model.cfg, d = device;
    const kvd = c.n_head_kv * c.head_dim, grp = c.n_head / c.n_head_kv; this.kvd = kvd;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const up = (arr) => { const b = d.createBuffer({ size: Math.max(256, Math.ceil(arr.byteLength / 4) * 4), usage: S }); d.queue.writeBuffer(b, 0, arr.buffer, arr.byteOffset, arr.byteLength); return b; };
    const mk = (n) => d.createBuffer({ size: Math.max(256, n * 4), usage: S });
    const G = {};
    for (const [g, { Q, D }] of Object.entries(model.groups)) { G[g] = { Q: up(Q), D: up(D) }; onProgress('Uploading weights to the GPU: group ' + g); }
    const B = this.B = {
      norm: up(model.norm), z: up(new Uint32Array(64)), x: mk(c.n_embd), xn: mk(c.n_embd), q: mk(c.n_embd), k: mk(kvd), v: mk(kvd), att: mk(c.n_embd), tmp: mk(c.n_embd),
      g: mk(c.n_ff), u: mk(c.n_ff), a: mk(c.n_ff), logits: mk(c.n_vocab), kc: mk(c.n_layer * maxPos * kvd), vc: mk(c.n_layer * maxPos * kvd),
    };
    const rt = ropeTables(maxPos, c.head_dim, c.rope_base); B.cos = up(rt.cos); B.sin = up(rt.sin);
    B.p = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    B.read = d.createBuffer({ size: c.n_vocab * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const pipes = {};
    const pipe = async (key, code) => {
      if (pipes[key]) return pipes[key];
      const mod = d.createShaderModule({ code }); const info = await mod.getCompilationInfo();
      const err = info.messages.find((x) => x.type === 'error'); if (err) throw new Error(key + ': ' + err.message + ' (line ' + err.lineNum + ')');
      return (pipes[key] = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } }));
    };
    onProgress('Compiling GPU kernels…');
    const invN = fr(1 / c.n_embd), eps = fr(c.eps);
    const P = {
      norm: await pipe('norm', K.rmsnorm(c.n_embd, invN, eps)), ropeQ: await pipe('ropeQ', K.rope(c.n_head, c.rope_neox)), ropeK: await pipe('ropeK', K.rope(c.n_head_kv, c.rope_neox)),
      store: await pipe('store', K.store(kvd)), attn: await pipe('attn', K.attn(maxPos, grp, kvd)), silu: await pipe('silu', K.silu(c.n_ff)), add: await pipe('add', K.add(c.n_embd)),
    };
    const res = (buf, offset = 0, size) => ({ buffer: buf, offset, size: size ?? (buf.size - offset) });
    const bg = (pl, entries) => d.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: entries.map(([binding, r]) => ({ binding, resource: r })) });
    const Z = [9, res(B.z)];
    const T = model.T, ops = [];
    const mv = async (name, X, Y) => {
      const t = T[name], g = G[t.group], bias = T[name.replace(/weight$/, 'bias')];
      for (let r0 = 0; r0 < t.rows; r0 += CHUNK) {
        const rows = Math.min(CHUNK, t.rows - r0);
        const pl = await pipe(`mv${t.cols}_${r0}_${bias ? 'b' : ''}`, K.matvec(t.cols, r0, !!bias));
        const e = [[0, res(g.Q, t.qo + r0 * t.cols, rows * t.cols)], [1, res(g.D, t.do + r0 * t.cols / 32 * 4, rows * t.cols / 32 * 4)], [2, res(X)], [3, res(Y)], Z];
        if (bias) e.push([4, res(B.norm, bias.no, t.rows * 4)]);
        ops.push([pl, bg(pl, e), rows]);
      }
    };
    const norm = (name, X, Y) => { const t = T[name]; ops.push([P.norm, bg(P.norm, [[0, res(X)], [1, res(B.norm, t.no, t.cols * 4)], [2, res(Y)], Z]), 1]); };
    const add = (X, Y) => ops.push([P.add, bg(P.add, [[0, res(X)], [1, res(Y)], Z]), Math.ceil(c.n_embd / 64)]);
    const slice = maxPos * kvd * 4;
    const ck = (buf, kind, layer, n) => ops.push(['ck', buf, kind, layer, n]);
    for (let l = 0; l < c.n_layer; l++) {
      const p = `blk.${l}.`;
      norm(p + 'attn_norm.weight', B.x, B.xn); ck(B.xn, 'h', l, c.n_embd);
      await mv(p + 'attn_q.weight', B.xn, B.q); await mv(p + 'attn_k.weight', B.xn, B.k); await mv(p + 'attn_v.weight', B.xn, B.v);
      ops.push([P.ropeQ, bg(P.ropeQ, [[0, res(B.q)], [1, res(B.cos)], [2, res(B.sin)], [3, res(B.p)], Z]), c.n_head]);
      ops.push([P.ropeK, bg(P.ropeK, [[0, res(B.k)], [1, res(B.cos)], [2, res(B.sin)], [3, res(B.p)], Z]), c.n_head_kv]);
      ck(B.q, 'q', l, c.n_embd); ck(B.k, 'k', l, kvd); ck(B.v, 'v', l, kvd);
      ops.push([P.store, bg(P.store, [[0, res(B.k)], [1, res(B.kc, l * slice, slice)], [3, res(B.p)]]), Math.ceil(kvd / 64)]);
      ops.push([P.store, bg(P.store, [[0, res(B.v)], [1, res(B.vc, l * slice, slice)], [3, res(B.p)]]), Math.ceil(kvd / 64)]);
      ops.push([P.attn, bg(P.attn, [[0, res(B.q)], [1, res(B.kc, l * slice, slice)], [2, res(B.vc, l * slice, slice)], [4, res(B.att)], [3, res(B.p)], Z]), c.n_head]); ck(B.att, 'att', l, c.n_embd);
      await mv(p + 'attn_output.weight', B.att, B.tmp); add(B.x, B.tmp); ck(B.x, 'xm', l, c.n_embd);
      norm(p + 'ffn_norm.weight', B.x, B.xn); ck(B.xn, 'h2', l, c.n_embd);
      await mv(p + 'ffn_gate.weight', B.xn, B.g); await mv(p + 'ffn_up.weight', B.xn, B.u); ck(B.g, 'g', l, c.n_ff); ck(B.u, 'u', l, c.n_ff);
      ops.push([P.silu, bg(P.silu, [[0, res(B.g)], [1, res(B.u)], [2, res(B.a)], Z]), Math.ceil(c.n_ff / 64)]); ck(B.a, 'a', l, c.n_ff);
      await mv(p + 'ffn_down.weight', B.a, B.tmp); add(B.x, B.tmp); ck(B.x, 'xo', l, c.n_embd);
    }
    norm('output_norm.weight', B.x, B.xn); ck(B.xn, 'hf', 0, c.n_embd);
    this.opsBody = ops.filter((o) => o[0] !== 'ck'); await mv(c.out_tensor, B.xn, B.logits); ck(B.logits, 'logits', 0, c.n_vocab);
    this.opsTrace = ops; this.opsAll = ops.filter((o) => o[0] !== 'ck');
    let off = 0; this.cks = []; for (const o of ops) if (o[0] === 'ck') { this.cks.push({ buf: o[1], kind: o[2], layer: o[3], n: o[4], off }); o.push(off); off += o[4] * 4; }
    this.traceBytes = off; this.traceRead = d.createBuffer({ size: off, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }
  async forward(token, pos, wantLogits = true) {
    const d = this.dev, B = this.B;
    d.queue.writeBuffer(B.p, 0, new Uint32Array([pos, token, 0, 0]));
    d.queue.writeBuffer(B.x, 0, embedRow(this.m, token));
    const enc = d.createCommandEncoder(); const pass = enc.beginComputePass();
    for (const [pl, g, n] of (wantLogits ? this.opsAll : this.opsBody)) { pass.setPipeline(pl); pass.setBindGroup(0, g); pass.dispatchWorkgroups(n); }
    pass.end();
    if (wantLogits) enc.copyBufferToBuffer(B.logits, 0, B.read, 0, this.m.cfg.n_vocab * 4);
    d.queue.submit([enc.finish()]);
    if (!wantLogits) { await d.queue.onSubmittedWorkDone(); return null; }
    await B.read.mapAsync(GPUMapMode.READ); const y = new Float32Array(B.read.getMappedRange().slice(0)); B.read.unmap();
    return y;
  }
  // Calls rec(vec, pos, kind, layer) for every checkpoint in protocol order (x0 on the CPU, the rest read
  // back from the GPU buffers right after the op that produced them). Returns the logits.
  async forwardTrace(token, pos, rec) {
    const d = this.dev, B = this.B;
    const x0 = rec(embedRow(this.m, token), pos, 'x0', 0);
    d.queue.writeBuffer(B.p, 0, new Uint32Array([pos, token, 0, 0]));
    d.queue.writeBuffer(B.x, 0, x0.buffer, x0.byteOffset, x0.byteLength);
    const enc = d.createCommandEncoder(); let pass = null;
    for (const o of this.opsTrace) {
      if (o[0] === 'ck') { if (pass) { pass.end(); pass = null; } enc.copyBufferToBuffer(o[1], 0, this.traceRead, o[5], o[4] * 4); continue; }
      if (!pass) pass = enc.beginComputePass();
      pass.setPipeline(o[0]); pass.setBindGroup(0, o[1]); pass.dispatchWorkgroups(o[2]);
    }
    if (pass) pass.end();
    d.queue.submit([enc.finish()]);
    await this.traceRead.mapAsync(GPUMapMode.READ); const all = this.traceRead.getMappedRange().slice(0); this.traceRead.unmap();
    let logits = null;
    for (const c of this.cks) { const v = rec(new Float32Array(all, c.off, c.n), pos, c.kind, c.layer); if (c.kind === 'logits') logits = v; }
    return logits;
  }
}
