// samebits: deterministic LLM inference (llama and qwen2 architectures), Q8_0 weights.
// One arithmetic, defined operation by operation in IEEE single precision.
// RefEngine computes it in JavaScript (Math.fround). GpuEngine computes it in WebGPU,
// with an anti-fusion barrier after every floating-point operation. Both must produce
// exactly the same logits, bit for bit, on any conforming GPU.

export const fr = Math.fround;
const F = new Float32Array(1), U = new Uint32Array(F.buffer);
const bitsOf = (x) => { F[0] = x; return U[0]; };
const fromBits = (b) => { U[0] = b >>> 0; return F[0]; };

// ---------- spec math functions (f32) ----------
export function rsqrt(a) {
  let y = fromBits(0x5f3759df - (bitsOf(a) >>> 1));
  const ha = fr(0.5 * a);
  for (let i = 0; i < 4; i++) { let t = fr(ha * y); t = fr(t * y); t = fr(1.5 - t); y = fr(y * t); }
  return y;
}
export function recip(a) {
  let r = fromBits(0x7ef311c3 - bitsOf(a));
  for (let i = 0; i < 4; i++) { let e = fr(a * r); e = fr(2 - e); r = fr(r * e); }
  return r;
}
export const EXPC = [1.0, 1.0, 0.5, 0.16666667, 0.041666668, 0.008333334, 0.0013888889].map(fr);
export const LOG2E = fr(1.442695), LN2 = fr(0.6931472);
export function pexp(x) {
  x = Math.min(Math.max(x, -80), 80);
  const t = fr(x * LOG2E); const n = Math.floor(fr(t + 0.5)); const r = fr(x - fr(n * LN2));
  let p = EXPC[6]; for (let i = 5; i >= 0; i--) p = fr(fr(p * r) + EXPC[i]);
  return fr(p * fromBits((n + 127) << 23));
}

// ---------- rotation tables (RoPE), in double using only + - * / ----------
function dexp(x) {
  const LN2H = 0.6931471803691238, LN2L = 1.9082149292705877e-10;
  const k = Math.round(x / 0.6931471805599453); let r = (x - k * LN2H) - k * LN2L;
  let s = 1, t = 1; for (let i = 1; i < 30; i++) { t = t * r / i; s += t; }
  let p = 1; const b = k >= 0 ? 2 : 0.5; for (let i = 0; i < Math.abs(k); i++) p *= b;
  return s * p;
}
function dsincos(x) {
  const P1 = 6.283185307179586, P2 = 2.4492935982947064e-16;
  const k = Math.round(x / 6.283185307179586); const r = (x - k * P1) - k * P2;
  let s = 0, c = 0, t = 1;
  for (let i = 0; i < 40; i++) { if (i > 0) t = t * r / i; const m = i % 4; if (m === 0) c += t; else if (m === 1) s += t; else if (m === 2) c -= t; else s -= t; }
  return [s, c];
}
const LN_BASE = { 10000: 9.210340371976184, 100000: 11.512925464970229, 1000000: 13.815510557964274 };
export function ropeTables(maxPos, headDim, base) {
  const half = headDim / 2, cos = new Float32Array(maxPos * half), sin = new Float32Array(maxPos * half);
  const lnb = LN_BASE[base]; if (lnb === undefined) throw new Error('unsupported rope base: ' + base);
  for (let i = 0; i < half; i++) {
    const theta = dexp(-(2 * i / headDim) * lnb);
    for (let p = 0; p < maxPos; p++) { const [s, c] = dsincos(p * theta); cos[p * half + i] = fr(c); sin[p * half + i] = fr(s); }
  }
  return { cos, sin };
}

// ---------- loading: Q8_0 -> int8 + f32 scales, in 256-byte aligned groups ----------
function f16(h) {
  const s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  let v; if (e === 0) v = m * 5.960464477539063e-8; else if (e === 31) v = m ? NaN : Infinity; else v = (1 + m / 1024) * Math.pow(2, e - 15);
  return fr(s ? -v : v);
}
// keep(t): optional filter; tensors it rejects get no memory (for a device that runs only some layers).
export function loadModel(meta, bytes, keep = null) {
  const cfg = meta.cfg, T = {}, tensors = meta.tensors.map((t) => ({ ...t })); // copies: meta is never modified
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const align = (n) => Math.ceil(n / 256) * 256;
  const sizes = {}; let normSize = 0;
  const groupOf = (name) => (name.startsWith('blk.') ? 'L' + name.split('.')[1] : 'out');
  for (const t of tensors) {
    if (keep && t.type === 'Q8_0' && !keep(t)) { t.group = null; continue; }
    if (t.type === 'Q8_0') { const g = (sizes[t.group = groupOf(t.name)] ??= { q: 0, d: 0 }); t.qo = g.q; g.q += align(t.rows * t.cols); t.do = g.d; g.d += align(t.rows * t.cols / 32 * 4); }
    else { t.no = normSize; normSize += align(t.cols * 4); }
  }
  const groups = {};
  for (const [g, s] of Object.entries(sizes)) groups[g] = { Q: new Int8Array(s.q), D: new Float32Array(s.d / 4) };
  const norm = new Float32Array(normSize / 4);
  for (const t of tensors) {
    if (t.type === 'Q8_0' && !t.group) { T[t.name] = t; continue; }
    if (t.type === 'Q8_0') {
      const { Q, D } = groups[t.group]; const nb = t.rows * t.cols / 32;
      for (let b = 0; b < nb; b++) {
        const o = t.offset + b * 34; D[t.do / 4 + b] = f16(dv.getUint16(o, true));
        Q.set(new Int8Array(bytes.buffer, bytes.byteOffset + o + 2, 32), t.qo + b * 32);
      }
    } else { for (let i = 0; i < t.cols; i++) norm[t.no / 4 + i] = dv.getFloat32(t.offset + i * 4, true); }
    T[t.name] = t;
  }
  return { cfg, T, groups, norm, vocab: meta.vocab };
}

// ---------- detokenization (byte-level BPE, GPT-2 style) ----------
let BYTE_DEC = null;
export function detok(vocab, ids) {
  if (!BYTE_DEC) {
    const bs = []; for (let i = 33; i <= 126; i++) bs.push(i); for (let i = 161; i <= 172; i++) bs.push(i); for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice(); let n = 0; for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    BYTE_DEC = new Map(); bs.forEach((b, i) => BYTE_DEC.set(String.fromCodePoint(cs[i]), b));
  }
  const out = []; for (const id of ids) for (const ch of vocab[id]) { const b = BYTE_DEC.get(ch); if (b !== undefined) out.push(b); }
  return new TextDecoder().decode(new Uint8Array(out));
}

// ---------- sampling (in JavaScript, identical everywhere) ----------
export function xorshift(seed) { let s = seed >>> 0 || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
export function sample(logits, temp, rnd) {
  let best = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  if (temp === 0) return best;
  const m = logits[best], p = new Float64Array(logits.length); let sum = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = dexp((logits[i] - m) / temp); sum += p[i]; }
  let u = rnd() * sum; for (let i = 0; i < p.length; i++) { u -= p[i]; if (u <= 0) return i; }
  return p.length - 1;
}

// ---------- token embedding (on the CPU, same arithmetic everywhere) ----------
export function embedRow(model, token) {
  const c = model.cfg, t = model.T[c.emb_tensor], { Q, D } = model.groups[t.group], x = new Float32Array(c.n_embd), nb = c.n_embd / 32;
  for (let k = 0; k < c.n_embd; k++) x[k] = fr(Q[t.qo + token * c.n_embd + k] * D[t.do / 4 + token * nb + (k >> 5)]);
  return x;
}

// ---------- reference engine (JavaScript) ----------
const LANES = 64;
export class RefEngine {
  constructor(model, maxPos = 256) {
    this.m = model; this.maxPos = maxPos; const c = model.cfg;
    this.rope = ropeTables(maxPos, c.head_dim, c.rope_base);
    this.kvd = c.n_head_kv * c.head_dim;
    this.kc = []; this.vc = [];
    for (let l = 0; l < c.n_layer; l++) { this.kc.push(new Float32Array(maxPos * this.kvd)); this.vc.push(new Float32Array(maxPos * this.kvd)); }
    this.invN = fr(1 / c.n_embd); this.eps = fr(c.eps);
  }
  matvec(name, x) {
    const t = this.m.T[name], { Q, D } = this.m.groups[t.group], bias = this.m.T[name.replace(/weight$/, 'bias')];
    const y = new Float32Array(t.rows), s = new Float32Array(LANES), nbr = t.cols / 32;
    for (let r = 0; r < t.rows; r++) {
      const qo = t.qo + r * t.cols, dof = t.do / 4 + r * nbr;
      for (let l = 0; l < LANES; l++) { let acc = 0; for (let k = l; k < t.cols; k += LANES) { const w = fr(Q[qo + k] * D[dof + (k >> 5)]); acc = fr(acc + fr(w * x[k])); } s[l] = acc; }
      for (let st = LANES / 2; st >= 1; st >>= 1) for (let l = 0; l < st; l++) s[l] = fr(s[l] + s[l + st]);
      y[r] = bias ? fr(s[0] + this.m.norm[bias.no / 4 + r]) : s[0];
    }
    return y;
  }
  rmsnorm(x, name) {
    const t = this.m.T[name], w = this.m.norm, wo = t.no / 4, n = x.length, s = new Float32Array(LANES);
    for (let l = 0; l < LANES; l++) { let acc = 0; for (let k = l; k < n; k += LANES) acc = fr(acc + fr(x[k] * x[k])); s[l] = acc; }
    for (let st = LANES / 2; st >= 1; st >>= 1) for (let l = 0; l < st; l++) s[l] = fr(s[l] + s[l + st]);
    const inv = rsqrt(fr(fr(s[0] * this.invN) + this.eps));
    const y = new Float32Array(n); for (let k = 0; k < n; k++) y[k] = fr(fr(x[k] * inv) * w[wo + k]);
    return y;
  }
  ropeInPlace(v, nHeads, pos) {
    const c = this.m.cfg, D = c.head_dim, half = D / 2;
    for (let h = 0; h < nHeads; h++) for (let i = 0; i < half; i++) {
      const a0 = c.rope_neox ? h * D + i : h * D + 2 * i, a1 = c.rope_neox ? a0 + half : a0 + 1;
      const x0 = v[a0], x1 = v[a1], co = this.rope.cos[pos * half + i], si = this.rope.sin[pos * half + i];
      v[a0] = fr(fr(x0 * co) - fr(x1 * si)); v[a1] = fr(fr(x0 * si) + fr(x1 * co));
    }
  }
  forward(token, pos) {
    const c = this.m.cfg, D = c.head_dim, kvd = this.kvd, grp = c.n_head / c.n_head_kv;
    let x = embedRow(this.m, token);
    for (let l = 0; l < c.n_layer; l++) {
      const p = `blk.${l}.`;
      const h = this.rmsnorm(x, p + 'attn_norm.weight');
      const q = this.matvec(p + 'attn_q.weight', h), k = this.matvec(p + 'attn_k.weight', h), v = this.matvec(p + 'attn_v.weight', h);
      this.ropeInPlace(q, c.n_head, pos); this.ropeInPlace(k, c.n_head_kv, pos);
      this.kc[l].set(k, pos * kvd); this.vc[l].set(v, pos * kvd);
      const att = new Float32Array(c.n_embd), sc = new Float32Array(pos + 1);
      for (let hd = 0; hd < c.n_head; hd++) {
        const kh = Math.floor(hd / grp), qo = hd * D;
        let mx = -Infinity;
        for (let t = 0; t <= pos; t++) { let acc = 0; const ko = t * kvd + kh * D; for (let j = 0; j < D; j++) acc = fr(acc + fr(q[qo + j] * this.kc[l][ko + j])); sc[t] = fr(acc * 0.125); if (sc[t] > mx) mx = sc[t]; }
        let sum = 0; for (let t = 0; t <= pos; t++) { sc[t] = pexp(fr(sc[t] - mx)); sum = fr(sum + sc[t]); }
        const inv = recip(sum);
        for (let t = 0; t <= pos; t++) sc[t] = fr(sc[t] * inv);
        for (let j = 0; j < D; j++) { let acc = 0; for (let t = 0; t <= pos; t++) acc = fr(acc + fr(sc[t] * this.vc[l][t * kvd + kh * D + j])); att[qo + j] = acc; }
      }
      const o = this.matvec(p + 'attn_output.weight', att);
      for (let i = 0; i < c.n_embd; i++) x[i] = fr(x[i] + o[i]);
      const h2 = this.rmsnorm(x, p + 'ffn_norm.weight');
      const g = this.matvec(p + 'ffn_gate.weight', h2), u = this.matvec(p + 'ffn_up.weight', h2);
      const a = new Float32Array(c.n_ff);
      for (let i = 0; i < c.n_ff; i++) { const e = pexp(-g[i]); const sg = fr(g[i] * recip(fr(1 + e))); a[i] = fr(sg * u[i]); }
      const d = this.matvec(p + 'ffn_down.weight', a);
      for (let i = 0; i < c.n_embd; i++) x[i] = fr(x[i] + d[i]);
    }
    return this.matvec(c.out_tensor, this.rmsnorm(x, 'output_norm.weight'));
  }
}

export async function hashF32(a) {
  const b = await crypto.subtle.digest('SHA-256', a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength));
  return [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, '0')).join('');
}
