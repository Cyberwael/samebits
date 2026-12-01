// The referee: owns no weights. Knows the public model metadata (shapes, names) and the model root.
// It settles a dispute between two provers by descending their Merkle trees to the first differing
// element, then recomputing that single element from proven inputs.
import { fr, pexp, recip, rsqrt, ropeTables, sample, xorshift } from './engine.js';
import { nodeHash, leafHash, verifyProof, vecTree, eq, hex, CHUNK } from './merkle.js';
import { layout, LAYER_KINDS } from './trace.js';
import { weightLeafSpec, modelId } from './commit.js';

function f16(h) {
  const s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  let v; if (e === 0) v = m * 5.960464477539063e-8; else if (e === 31) v = m ? NaN : Infinity; else v = (1 + m / 1024) * Math.pow(2, e - 15);
  return fr(s ? -v : v);
}
const LANES = 64;
const u32 = (x) => new Uint32Array(new Float32Array([x]).buffer)[0];
const levelSizes = (n) => { const s = [n]; while (s[s.length - 1] > 1) s.push(Math.ceil(s[s.length - 1] / 2)); return s; };

class Lose extends Error { constructor(who, why) { super(`${who}: ${why}`); this.who = who; this.why = why; } }

export class Referee {
  // publicMeta: { cfg, tensors } (shapes only). weightsRoot: Merkle root of the weights. expectedId (hex, optional):
  // the published model id, which also commits to cfg and the tensor table; if given, publicMeta must match it.
  constructor(publicMeta, weightsRoot, expectedId = null) {
    this.meta = publicMeta; this.cfg = publicMeta.cfg; this.root = weightsRoot; this.ws = weightLeafSpec(publicMeta);
    this.modelId = hex(modelId(publicMeta, weightsRoot));
    if (expectedId && expectedId !== this.modelId) throw new Error('model metadata or weights root do not match the published model id');
    this.L = layout(this.cfg); this.stats = { hashes: 0, bytes: 0, queries: 0 };
  }
  // Any malformed answer or exception from a party makes that party lose (except retryable fetch requests).
  ask(party, f) {
    try { return f(); }
    catch (e) { if (e instanceof Lose || (e && e.retry)) throw e; throw new Lose(party.name, 'invalid answer: ' + String((e && e.message) || e).slice(0, 120)); }
  }
  // ---------- verified data access ----------
  vector(party, g) {
    if (this.dry) { this.wanted.add(g); return new Float32Array(this.L.size[this.L.decode(g).kind]); }
    this.stats.queries++;
    const v = this.ask(party, () => party.vector(g));
    if (!v || !(v.bytes instanceof Uint8Array) || !(v.root instanceof Uint8Array) || v.root.length !== 32 || !Array.isArray(v.proof)) throw new Lose(party.name, `vector ${g}: malformed answer`);
    this.stats.bytes += v.bytes.length + 32 * (v.proof.length + 1);
    const expectLen = this.L.size[this.L.decode(g).kind];
    if (v.bytes.length !== expectLen * 4) throw new Lose(party.name, `vector ${g} has wrong length`);
    const vec = new Float32Array(v.bytes.buffer.slice(v.bytes.byteOffset, v.bytes.byteOffset + v.bytes.byteLength));
    if (!eq(vecTree(vec).root, v.root)) throw new Lose(party.name, `vector ${g} does not match its root`);
    if (!this.ask(party, () => verifyProof(party.claim.traceRoot, party.claim.nCheckpoints, g, v.root, v.proof))) throw new Lose(party.name, `vector ${g} not in its trace`);
    return vec;
  }
  weight(party, name, idx) {
    const s = this.ws.spec[name]; if (!s || idx < 0 || idx >= s.count) throw new Error('bad weight query');
    if (this.dry) { this.wantedW.push([name, idx]); return new Uint8Array(s.q ? s.rowBytes : 64); }
    this.stats.queries++;
    const w = this.ask(party, () => party.weight(name, idx));
    if (!w || !(w.bytes instanceof Uint8Array) || w.bytes.length !== (s.q ? s.rowBytes : 64) || !Array.isArray(w.proof)) throw new Lose(party.name, `weight ${name}[${idx}]: malformed answer`);
    this.stats.bytes += w.bytes.length + 32 * w.proof.length;
    if (!this.ask(party, () => verifyProof(this.root, this.ws.n, s.start + idx, leafHash(w.bytes), w.proof))) throw new Lose(party.name, `weight ${name}[${idx}] not in the model`);
    return w.bytes;
  }
  rowDot(party, name, r, x) { // one output element of matvec, spec order
    const t = this.ws.spec[name], b = this.weight(party, name, r), dv = new DataView(b.buffer, b.byteOffset, b.byteLength), s = new Float32Array(LANES);
    const q = (k) => { const blk = k >> 5; return { d: f16(dv.getUint16(blk * 34, true)), q: dv.getInt8(blk * 34 + 2 + (k & 31)) }; };
    for (let l = 0; l < LANES; l++) { let acc = 0; for (let k = l; k < t.cols; k += LANES) { const { d, q: qq } = q(k); const w = fr(qq * d); acc = fr(acc + fr(w * x[k])); } s[l] = acc; }
    for (let st = LANES / 2; st >= 1; st >>= 1) for (let l = 0; l < st; l++) s[l] = fr(s[l] + s[l + st]);
    const bn = name.replace(/weight$/, 'bias');
    if (this.ws.spec[bn]) { const bb = this.weight(party, bn, r >> 4); return fr(s[0] + new Float32Array(bb.buffer.slice(bb.byteOffset, bb.byteOffset + 64))[r & 15]); }
    return s[0];
  }
  f32w(party, name, e) { const bb = this.weight(party, name, e >> 4); return new Float32Array(bb.buffer.slice(bb.byteOffset, bb.byteOffset + 64))[e & 15]; }
  rmsElem(party, x, name, e) {
    const n = x.length, s = new Float32Array(LANES);
    for (let l = 0; l < LANES; l++) { let acc = 0; for (let k = l; k < n; k += LANES) acc = fr(acc + fr(x[k] * x[k])); s[l] = acc; }
    for (let st = LANES / 2; st >= 1; st >>= 1) for (let l = 0; l < st; l++) s[l] = fr(s[l] + s[l + st]);
    const inv = rsqrt(fr(fr(s[0] * fr(1 / this.cfg.n_embd)) + fr(this.cfg.eps)));
    return fr(fr(x[e] * inv) * this.f32w(party, name, e));
  }

  // ---------- recompute element e of checkpoint g, using inputs from `src` ----------
  recompute(src, claim, g, e) {
    const c = this.cfg, L = this.L, { pos, kind, layer: l } = L.decode(g), I = (p, k, ly = 0) => L.index(p, k, ly);
    const layerIn = (p, ly) => (ly === 0 ? I(p, 'x0') : I(p, 'xo', ly - 1));
    const P = claim.prompt.length, blk = `blk.${l}.`, D = c.head_dim, kvd = c.n_head_kv * D;
    switch (kind) {
      case 'x0': {
        const tok = pos === 0 ? claim.prompt[0] : new Uint32Array(this.vector(src, I(pos - 1, 'tok')).buffer)[0];
        if (tok >= c.n_vocab) return NaN;
        const emb = this.ws.spec[c.emb_tensor], b = this.weight(src, c.emb_tensor, tok), dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
        return fr(dv.getInt8((e >> 5) * 34 + 2 + (e & 31)) * f16(dv.getUint16((e >> 5) * 34, true)));
      }
      case 'h': return this.rmsElem(src, this.vector(src, layerIn(pos, l)), blk + 'attn_norm.weight', e);
      case 'h2': return this.rmsElem(src, this.vector(src, I(pos, 'xm', l)), blk + 'ffn_norm.weight', e);
      case 'hf': return this.rmsElem(src, this.vector(src, I(pos, 'xo', c.n_layer - 1)), 'output_norm.weight', e);
      case 'v': return this.rowDot(src, blk + 'attn_v.weight', e, this.vector(src, I(pos, 'h', l)));
      case 'q': case 'k': {
        const h = this.vector(src, I(pos, 'h', l)), name = blk + (kind === 'q' ? 'attn_q.weight' : 'attn_k.weight');
        const head = Math.floor(e / D), r = e % D, half = D / 2;
        let i, a0, a1; if (c.rope_neox) { i = r % half; a0 = head * D + i; a1 = a0 + half; } else { i = r >> 1; a0 = head * D + 2 * i; a1 = a0 + 1; }
        const x0 = this.rowDot(src, name, a0, h), x1 = this.rowDot(src, name, a1, h);
        const rt = this.rope || (this.rope = ropeTables(256, D, c.rope_base)), co = rt.cos[pos * half + i], si = rt.sin[pos * half + i];
        return e === a0 ? fr(fr(x0 * co) - fr(x1 * si)) : fr(fr(x0 * si) + fr(x1 * co));
      }
      case 'att': {
        const grp = c.n_head / c.n_head_kv, hd = Math.floor(e / D), j = e % D, kh = Math.floor(hd / grp), qo = hd * D;
        const q = this.vector(src, I(pos, 'q', l)), K = [], V = [];
        for (let t = 0; t <= pos; t++) { K.push(this.vector(src, I(t, 'k', l))); V.push(this.vector(src, I(t, 'v', l))); }
        const sc = new Float32Array(pos + 1); let mx = -Infinity;
        for (let t = 0; t <= pos; t++) { let acc = 0; for (let jj = 0; jj < D; jj++) acc = fr(acc + fr(q[qo + jj] * K[t][kh * D + jj])); sc[t] = fr(acc * 0.125); if (sc[t] > mx) mx = sc[t]; }
        let sum = 0; for (let t = 0; t <= pos; t++) { sc[t] = pexp(fr(sc[t] - mx)); sum = fr(sum + sc[t]); }
        const inv = recip(sum); for (let t = 0; t <= pos; t++) sc[t] = fr(sc[t] * inv);
        let acc = 0; for (let t = 0; t <= pos; t++) acc = fr(acc + fr(sc[t] * V[t][kh * D + j]));
        return acc;
      }
      case 'xm': return fr(this.vector(src, layerIn(pos, l))[e] + this.rowDot(src, blk + 'attn_output.weight', e, this.vector(src, I(pos, 'att', l))));
      case 'g': return this.rowDot(src, blk + 'ffn_gate.weight', e, this.vector(src, I(pos, 'h2', l)));
      case 'u': return this.rowDot(src, blk + 'ffn_up.weight', e, this.vector(src, I(pos, 'h2', l)));
      case 'a': {
        const g = this.vector(src, I(pos, 'g', l))[e], u = this.vector(src, I(pos, 'u', l))[e];
        const ex = pexp(-g); const sg = fr(g * recip(fr(1 + ex))); return fr(sg * u);
      }
      case 'xo': return fr(this.vector(src, I(pos, 'xm', l))[e] + this.rowDot(src, blk + 'ffn_down.weight', e, this.vector(src, I(pos, 'a', l))));
      case 'logits': return this.rowDot(src, c.out_tensor, e, this.vector(src, I(pos, 'hf')));
      case 'tok': {
        if (pos < P - 1) return new Float32Array(new Uint32Array([claim.prompt[pos + 1]]).buffer)[0];
        const logits = this.vector(src, I(pos, 'logits')), rnd = xorshift(claim.seed);
        if (claim.temp > 0) for (let j = 0; j < pos - (P - 1); j++) rnd();
        return new Float32Array(new Uint32Array([sample(logits, claim.temp, rnd)]).buffer)[0];
      }
    }
    throw new Error('unknown kind ' + kind);
  }

  tokIndices(claim) { const P = claim.prompt.length; return Array.from({ length: claim.n }, (_, j) => this.L.index(P - 1 + j, 'tok')); }
  tokensMatch(party) {
    const c = party.claim; if (!Array.isArray(c.tokens) || c.tokens.length !== c.n) return false;
    return this.tokIndices(c).every((g, j) => new Uint32Array(this.vector(party, g).buffer)[0] === c.tokens[j]);
  }
  // Which checkpoint vectors does recomputing element (g, e) read? (dry run, no verification)
  inputsFor(src, claim, g, e) {
    this.dry = true; this.wanted = new Set(); this.wantedW = [];
    try { this.recompute(src, claim, g, e); } finally { this.dry = false; }
    return [...this.wanted];
  }

  weightsFor(src, claim, g, e) { this.inputsFor(src, claim, g, e); return this.wantedW.slice(); }

  // ---------- leftmost-difference descent ----------
  descend(A, B, rootA, rootB, n, chA, chB) {
    const sizes = levelSizes(n); let i = 0;
    const check = (who, ch, parent, lv, idx) => {
      const ans = this.ask({ name: who }, () => ch(lv, idx)); if (!Array.isArray(ans)) throw new Lose(who, 'malformed tree node');
      const [l, r] = ans; this.stats.bytes += 64; this.stats.queries++;
      const hasR = 2 * idx + 1 < sizes[lv - 1];
      const ok32 = (x) => x instanceof Uint8Array && x.length === 32;
      if (!ok32(l) || (hasR ? !ok32(r) : r)) throw new Lose(who, 'malformed tree node');
      const p = hasR ? nodeHash(l, r) : l; this.stats.hashes++;
      if (!eq(p, parent)) throw new Lose(who, 'tree node does not match its parent');
      return [l, r];
    };
    let pa = rootA, pb = rootB;
    for (let lv = sizes.length - 1; lv > 0; lv--) {
      const [la, ra] = check(A.name, chA, pa, lv, i), [lb, rb] = check(B.name, chB, pb, lv, i);
      if (!eq(la, lb)) { i = 2 * i; pa = la; pb = lb; } else { i = 2 * i + 1; pa = ra; pb = rb; }
    }
    return { i, la: pa, lb: pb };
  }

  // ---------- full arbitration ----------
  // The task is fixed by whoever asks for arbitration, never by the provers.
  validateTask(t) {
    const c = this.cfg, ok = t && Array.isArray(t.prompt) && t.prompt.length >= 1 && t.prompt.every((x) => Number.isInteger(x) && x >= 0 && x < c.n_vocab)
      && Number.isInteger(t.n) && t.n >= 1 && t.prompt.length + t.n - 1 <= 256 && typeof t.temp === 'number' && t.temp >= 0 && Number.isInteger(t.seed);
    if (!ok) throw new Error('invalid task');
  }
  arbitrate(A, B, task) {
    const t0 = performance.now(); this.stats = { hashes: 0, bytes: 0, queries: 0 }; this.lastAt = null;
    this.validateTask(task);
    const n = this.L.per * (task.prompt.length + task.n - 1), bad = [];
    for (const P of [A, B]) {
      const c = P && P.claim;
      const fits = c && JSON.stringify(c.prompt) === JSON.stringify(task.prompt) && c.temp === task.temp && c.seed === task.seed && c.n === task.n
        && c.traceRoot instanceof Uint8Array && c.traceRoot.length === 32 && c.nCheckpoints === n;
      if (!fits) bad.push(P.name);
    }
    if (bad.length) return this.done(t0, bad.join(' and '), 'claim does not fit the task', {});
    const ca = A.claim, cb = B.claim;
    // Each claim's output tokens must be the ones recorded in its own trace.
    for (const P of [A, B]) {
      try { if (!this.tokensMatch(P)) return this.done(t0, P.name, 'claimed text differs from its own trace', {}); }
      catch (err) { if (err instanceof Lose) return this.done(t0, err.who, err.why, {}); throw err; }
    }
    if (eq(ca.traceRoot, cb.traceRoot)) return { result: 'agree', tokens: ca.tokens, ms: performance.now() - t0 };
    try {
      const d1 = this.descend(A, B, ca.traceRoot, cb.traceRoot, n, (lv, i) => A.traceChildren(lv, i), (lv, i) => B.traceChildren(lv, i));
      const g = d1.i, { pos, kind, layer } = this.L.decode(g), size = this.L.size[kind];
      // d1.la / d1.lb are the two vector roots of checkpoint g (leaves reached by the verified descent)
      const nc = Math.ceil(size / CHUNK);
      const d2 = this.descend(A, B, d1.la, d1.lb, nc, (lv, i) => A.vecChildren(g, lv, i), (lv, i) => B.vecChildren(g, lv, i));
      const c = d2.i, ka = this.ask(A, () => A.chunk(g, c)), kb = this.ask(B, () => B.chunk(g, c)); this.stats.bytes += 128;
      for (const [P, k] of [[A, ka], [B, kb]]) if (!(k instanceof Uint8Array) || k.length !== CHUNK * 4) throw new Lose(P.name, 'chunk is not 64 bytes');
      const lfA = d2.la, lfB = d2.lb;
      if (!eq(leafHash(ka), lfA)) throw new Lose(A.name, 'chunk does not match its tree');
      if (!eq(leafHash(kb), lfB)) throw new Lose(B.name, 'chunk does not match its tree');
      const wa = new Uint32Array(ka.buffer.slice(ka.byteOffset, ka.byteOffset + 64)), wb = new Uint32Array(kb.buffer.slice(kb.byteOffset, kb.byteOffset + 64));
      let j = 0; while (j < CHUNK && wa[j] === wb[j]) j++;
      if (j === CHUNK) throw new Error('internal: differing leaves with equal chunks');
      const e = c * CHUNK + j;
      if (e >= size) { const pad = (w) => w[j] !== 0; return this.done(t0, pad(wa) ? A.name : B.name, 'non-zero padding', { g, pos, kind, layer, e }); }
      // recompute from inputs (checkpoints < g agree, so either party's proofs are valid for honest data)
      let val; this.lastAt = { g, e };
      try { val = this.recompute(A, ca, g, e); } catch (err) { if (!(err instanceof Lose)) throw err; const v2 = this.recompute(B, cb, g, e); return this.done(t0, A.name, err.why, { g, pos, kind, layer, e, value: v2 }); }
      const want = u32(val), okA = wa[j] === want, okB = wb[j] === want;
      const at = { g, pos, kind, layer, e, expected: val, claimedA: new Float32Array(wa.buffer)[j], claimedB: new Float32Array(wb.buffer)[j] };
      if (okA && !okB) return this.done(t0, B.name, `wrong value for ${kind}`, at);
      if (okB && !okA) return this.done(t0, A.name, `wrong value for ${kind}`, at);
      if (okA && okB) throw new Error('internal: both values correct at the first difference');
      return this.done(t0, `${A.name} and ${B.name}`, `both wrong for ${kind}`, at);
    } catch (err) {
      if (err instanceof Lose) return this.done(t0, err.who, err.why, {});
      throw err;
    }
  }
  done(t0, loser, why, at) { return { result: 'decided', loser, why, at, ms: +(performance.now() - t0).toFixed(1), stats: { ...this.stats } }; }
}
