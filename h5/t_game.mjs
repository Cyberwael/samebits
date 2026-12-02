// End-to-end tests of H5 on SmolLM2 135M: honest provers agree, every cheater loses, the referee never errs.
import { readFileSync } from 'node:fs';
import { loadModel } from './engine.js';
import { generate, layout, LAYER_KINDS } from './trace.js';
import { commitModel, Prover } from './commit.js';
import { Referee } from './referee.js';
import { hex } from './merkle.js';

const dir = process.argv[2] || process.env.MODEL_DIR || new URL('../models/smollm2-135m', import.meta.url).pathname, N = +(process.argv[3] || 3), TEMP = +(process.argv[4] || 0), ONLY = process.argv[5] || '';
const meta = JSON.parse(readFileSync(dir + '/model.json', 'utf8')), bytes = new Uint8Array(readFileSync(dir + '/weights.bin'));
const model = loadModel(meta, bytes), L = layout(model.cfg), P = meta.prompt.length;
let t = Date.now(); const mc = commitModel(meta, bytes); console.log(`model root ${hex(mc.tree.root).slice(0, 16)}… (${mc.ws.n} leaves, ${(Date.now() - t) / 1000}s)`);
const publicMeta = { cfg: meta.cfg, tensors: meta.tensors.map(({ name, type, rows, cols, offset }) => ({ name, type, rows, cols, offset })) };
const opts = { n: N, temp: TEMP, seed: 7 };
const mk = (name, tamper, m = model, b = bytes) => { const t0 = Date.now(); const { claim, trace } = generate(m, meta.prompt, { ...opts, tamper }); const p = new Prover(name, meta, b, mc, claim, trace); console.log(`  ${name}: tokens ${claim.tokens.join(',')} (${(Date.now() - t0) / 1000}s)`); return p; };
let fails = 0; const ok = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) fails++; };

const TASK = { prompt: meta.prompt, temp: TEMP, seed: 7, n: N };
const honest = mk('honest');
const ref = new Referee(publicMeta, mc.tree.root);

// 1. Referee recomputation equals the engine, for every checkpoint kind
if (!ONLY || ONLY === 'elems') {
  const kinds = ['x0', ...LAYER_KINDS, 'hf', 'logits', 'tok'], positions = [0, Math.floor(P / 2), P - 1 + N - 1];
  let checked = 0, bad = 0; const t1 = Date.now();
  for (const pos of positions) for (const kind of kinds) for (const layer of (LAYER_KINDS.includes(kind) ? [0, model.cfg.n_layer - 1] : [0])) {
    const g = L.index(pos, kind, layer), size = L.size[kind];
    for (const e of [...new Set([0, 1, size - 1, (size * 0.37) | 0, (size * 0.81) | 0])].filter((x) => x < size)) {
      const v = ref.recompute(honest, honest.claim, g, e), want = honest.trace[g][e];
      checked++; if (!Object.is(Math.fround(v), want) && !(Number.isNaN(v) && Number.isNaN(want))) { bad++; console.log('  mismatch', pos, kind, layer, e, v, want); }
    }
  }
  ok(bad === 0, `referee recomputes ${checked} elements across all checkpoint kinds bit-exactly (${(Date.now() - t1) / 1000}s)`);
}

// 2. Two honest provers agree
const honest2 = mk('honest-2');
ok(ref.arbitrate(honest, honest2, TASK).result === 'agree', 'two honest provers agree');

// 3. Cheaters
const flip = (where) => (vec, pos, kind, layer) => {
  if (pos === where.pos && kind === where.kind && layer === (where.layer || 0)) { const c = new Float32Array(vec); const u = new Uint32Array(c.buffer); u[where.e] ^= 1; return c; }
};
const cases = [
  { pos: 0, kind: 'x0', e: 5 }, { pos: 3, kind: 'h', layer: 2, e: 100 }, { pos: P - 1, kind: 'q', layer: 7, e: 63 }, { pos: 4, kind: 'k', layer: 29, e: 1 },
  { pos: P - 2, kind: 'v', layer: 0, e: 191 }, { pos: P - 1, kind: 'att', layer: 15, e: 300 }, { pos: 1, kind: 'xm', layer: 3, e: 0 }, { pos: 2, kind: 'h2', layer: 11, e: 575 },
  { pos: P - 1, kind: 'g', layer: 20, e: 1000 }, { pos: 6, kind: 'u', layer: 5, e: 1535 }, { pos: 7, kind: 'a', layer: 9, e: 42 }, { pos: P, kind: 'xo', layer: 29, e: 77 },
  { pos: P - 1, kind: 'hf', e: 9 }, { pos: P - 1 + N - 1, kind: 'logits', e: 12345 },
];
for (const cs of (ONLY && ONLY !== 'cheat' ? [] : cases)) {
  const ch = mk(`flip ${cs.kind}@${cs.pos}/${cs.layer || 0}[${cs.e}]`, flip(cs));
  for (const [A, B] of [[honest, ch], [ch, honest]]) {
    const r = ref.arbitrate(A, B, TASK);
    ok(r.loser === ch.name && r.at.pos === cs.pos && r.at.kind === cs.kind && (r.at.layer || 0) === (cs.layer || 0) && r.at.e === cs.e,
      `${ch.name} loses (${A === honest ? 'as B' : 'as A'}): ${r.why} at ${r.at.kind}@${r.at.pos}/${r.at.layer}[${r.at.e}], ${r.ms} ms, ${r.stats.queries} queries, ${(r.stats.bytes / 1024).toFixed(1)} KB`);
  }
}

// 4. Wrong token choice (claims another token than the logits give)
if (!ONLY || ONLY === 'cheat') {
  const tokCheat = mk('wrong-token', (vec, pos, kind) => { if (kind === 'tok' && pos === P - 1) return new Float32Array(new Uint32Array([1234]).buffer); });
  const r = ref.arbitrate(honest, tokCheat, TASK); ok(r.loser === tokCheat.name && r.at.kind === 'tok', `wrong-token loses: ${r.why} at ${r.at.kind}@${r.at.pos}`);
  // 5. Different weights (one row of a layer changed), still claiming the published model root
  const b2 = bytes.slice(); const t9 = meta.tensors.find((x) => x.name === 'blk.9.ffn_down.weight'); b2[t9.offset + 40 * (t9.cols / 32) * 34 + 2] ^= 0x01;
  const wc = mk('cheap-weights', null, loadModel(meta, b2), bytes);
  const r2 = ref.arbitrate(wc, honest, TASK); ok(r2.loser === wc.name, `cheap-weights loses: ${r2.why} at ${r2.at.kind}@${r2.at.pos}/${r2.at.layer}[${r2.at.e}]`);
  // 5b. Claims another text than its own trace holds
  const lyingClaim = Object.create(honest2); lyingClaim.name = 'lying-claim'; lyingClaim.claim = { ...honest2.claim, tokens: [1653, 260, 9999] };
  const r5 = ref.arbitrate(honest, lyingClaim, TASK); ok(r5.loser === 'lying-claim', `lying-claim loses: ${r5.why}`);
  const r6 = ref.arbitrate(honest, honest2, TASK); ok(r6.result === 'agree' && r6.tokens.join() === honest.claim.tokens.join(), 'agreement returns the verified text');
  // 5c. Claim for another task (other seed) loses; invalid answers lose instead of crashing
  const otherTask = Object.create(honest2); otherTask.name = 'other-task'; otherTask.claim = { ...honest2.claim, seed: 8 };
  const r7 = ref.arbitrate(honest, otherTask, TASK); ok(r7.loser === 'other-task', `claim for another task loses: ${r7.why}`);
  const thrower = Object.create(wc); thrower.name = 'thrower'; thrower.chunk = () => { throw new Error('no'); };
  const r8 = ref.arbitrate(honest, thrower, TASK); ok(r8.loser === 'thrower', `refusing prover loses: ${r8.why}`);
  // 6. Liar: serves tree nodes that don't match its committed root
  const liar = Object.create(honest2); liar.name = 'liar'; liar.claim = { ...honest2.claim, traceRoot: wc.claim.traceRoot };
  const r3 = ref.arbitrate(honest, liar, TASK); ok(r3.loser === 'liar', `liar loses: ${r3.why}`);
  // 7. Prover serving fake inputs during recomputation (vector not in its trace)
  const faker = Object.create(wc); faker.name = 'faker'; faker.vector = (g) => { const v = wc.vector(g); v.bytes = v.bytes.slice(); v.bytes[0] ^= 1; return v; };
  const r4 = ref.arbitrate(faker, honest, TASK); ok(r4.loser === 'faker', `faker loses: ${r4.why}`);
}
console.log(fails ? `\n${fails} FAILURES` : '\nALL PASS');
