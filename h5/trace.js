// TraceEngine: the samebits reference arithmetic, recording every checkpoint of PROTOCOL.md.
import { RefEngine, embedRow, sample, xorshift, fr, pexp, recip } from './engine.js';

export const LAYER_KINDS = ['h', 'q', 'k', 'v', 'att', 'xm', 'h2', 'g', 'u', 'a', 'xo'];
export function layout(cfg) {
  const per = 1 + LAYER_KINDS.length * cfg.n_layer + 3;
  const kvd = cfg.n_head_kv * cfg.head_dim;
  const size = { x0: cfg.n_embd, h: cfg.n_embd, q: cfg.n_embd, k: kvd, v: kvd, att: cfg.n_embd, xm: cfg.n_embd, h2: cfg.n_embd, g: cfg.n_ff, u: cfg.n_ff, a: cfg.n_ff, xo: cfg.n_embd, hf: cfg.n_embd, logits: cfg.n_vocab, tok: 1 };
  return {
    per, size,
    index(pos, kind, layer = 0) {
      if (kind === 'x0') return pos * per;
      if (kind === 'hf') return pos * per + per - 3;
      if (kind === 'logits') return pos * per + per - 2;
      if (kind === 'tok') return pos * per + per - 1;
      return pos * per + 1 + layer * LAYER_KINDS.length + LAYER_KINDS.indexOf(kind);
    },
    decode(g) {
      const pos = Math.floor(g / per), r = g % per;
      if (r === 0) return { pos, kind: 'x0', layer: 0 };
      if (r === per - 3) return { pos, kind: 'hf', layer: 0 };
      if (r === per - 2) return { pos, kind: 'logits', layer: 0 };
      if (r === per - 1) return { pos, kind: 'tok', layer: 0 };
      const j = r - 1; return { pos, kind: LAYER_KINDS[j % LAYER_KINDS.length], layer: Math.floor(j / LAYER_KINDS.length) };
    },
  };
}
export const tokVec = (t) => new Float32Array(new Uint32Array([t]).buffer);
export const vecTok = (v) => new Uint32Array(v.buffer, v.byteOffset, 1)[0];

export class TraceEngine extends RefEngine {
  // rec(vec) is called for every checkpoint, in protocol order. A cheater can wrap rec to alter values.
  forwardTrace(token, pos, rec) {
    const c = this.m.cfg, D = c.head_dim, kvd = this.kvd, grp = c.n_head / c.n_head_kv;
    let x = rec(embedRow(this.m, token), pos, 'x0', 0);
    for (let l = 0; l < c.n_layer; l++) {
      const p = `blk.${l}.`;
      const h = rec(this.rmsnorm(x, p + 'attn_norm.weight'), pos, 'h', l);
      let q = this.matvec(p + 'attn_q.weight', h), k = this.matvec(p + 'attn_k.weight', h), v = this.matvec(p + 'attn_v.weight', h);
      this.ropeInPlace(q, c.n_head, pos); this.ropeInPlace(k, c.n_head_kv, pos);
      q = rec(q, pos, 'q', l); k = rec(k, pos, 'k', l); v = rec(v, pos, 'v', l);
      this.kc[l].set(k, pos * kvd); this.vc[l].set(v, pos * kvd);
      const att = new Float32Array(c.n_embd), sc = new Float32Array(pos + 1);
      for (let hd = 0; hd < c.n_head; hd++) {
        const kh = Math.floor(hd / grp), qo = hd * D; let mx = -Infinity;
        for (let t = 0; t <= pos; t++) { let acc = 0; const ko = t * kvd + kh * D; for (let j = 0; j < D; j++) acc = fr(acc + fr(q[qo + j] * this.kc[l][ko + j])); sc[t] = fr(acc * 0.125); if (sc[t] > mx) mx = sc[t]; }
        let sum = 0; for (let t = 0; t <= pos; t++) { sc[t] = pexp(fr(sc[t] - mx)); sum = fr(sum + sc[t]); }
        const inv = recip(sum); for (let t = 0; t <= pos; t++) sc[t] = fr(sc[t] * inv);
        for (let j = 0; j < D; j++) { let acc = 0; for (let t = 0; t <= pos; t++) acc = fr(acc + fr(sc[t] * this.vc[l][t * kvd + kh * D + j])); att[qo + j] = acc; }
      }
      const attR = rec(att, pos, 'att', l);
      const o = this.matvec(p + 'attn_output.weight', attR);
      const xm = new Float32Array(c.n_embd); for (let i = 0; i < c.n_embd; i++) xm[i] = fr(x[i] + o[i]);
      x = rec(xm, pos, 'xm', l);
      const h2 = rec(this.rmsnorm(x, p + 'ffn_norm.weight'), pos, 'h2', l);
      const g = rec(this.matvec(p + 'ffn_gate.weight', h2), pos, 'g', l), u = rec(this.matvec(p + 'ffn_up.weight', h2), pos, 'u', l);
      const a = new Float32Array(c.n_ff);
      for (let i = 0; i < c.n_ff; i++) { const e = pexp(-g[i]); const sg = fr(g[i] * recip(fr(1 + e))); a[i] = fr(sg * u[i]); }
      const aR = rec(a, pos, 'a', l);
      const d = this.matvec(p + 'ffn_down.weight', aR);
      const xo = new Float32Array(c.n_embd); for (let i = 0; i < c.n_embd; i++) xo[i] = fr(x[i] + d[i]);
      x = rec(xo, pos, 'xo', l);
    }
    const hf = rec(this.rmsnorm(x, 'output_norm.weight'), pos, 'hf', 0);
    return rec(this.matvec(c.out_tensor, hf), pos, 'logits', 0);
  }
}

// Run a generation and return { claim, trace: Float32Array[] }.
// tamper(vec, pos, kind, layer) may return a modified copy (used by cheaters); default identity.
export function generate(model, prompt, { n, temp = 0, seed = 7, tamper = null, maxPos = 256 } = {}) {
  const eng = new TraceEngine(model, maxPos), L = layout(model.cfg), trace = [];
  const rec = (vec, pos, kind, layer) => { const v = tamper ? tamper(vec, pos, kind, layer) || vec : vec; if (trace.length !== L.index(pos, kind, layer)) throw new Error('order'); trace.push(v); return v; };
  const rnd = xorshift(seed), out = [];
  let tok = prompt[0];
  for (let pos = 0; ; pos++) {
    const logits = eng.forwardTrace(tok, pos, rec);
    const gen = pos >= prompt.length - 1;
    let next = gen ? sample(logits, temp, rnd) : prompt[pos + 1];
    next = vecTok(rec(tokVec(next), pos, 'tok', 0));
    if (gen) out.push(next);
    if (gen && out.length >= n) break; // fixed length (EOS does not stop): both parties' traces have the same shape
    tok = next;
  }
  return { claim: { prompt, temp, seed, n, tokens: out }, trace };
}
