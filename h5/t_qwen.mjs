// H5 on Qwen2.5 0.5B (qwen2 arch: q/k/v biases, neox rope): referee recomputation of every kind + one cheater, JS only.
import { readFileSync } from 'node:fs';
import { loadModel } from './engine.js';
import { generate, layout, LAYER_KINDS } from './trace.js';
import { commitModel, Prover } from './commit.js';
import { Referee } from './referee.js';
import { hex } from './merkle.js';
const dir = process.argv[2] || process.env.MODEL_DIR || new URL('../models/qwen2.5-0.5b', import.meta.url).pathname, meta = JSON.parse(readFileSync(dir + '/model.json', 'utf8')), bytes = new Uint8Array(readFileSync(dir + '/weights.bin'));
const model = loadModel(meta, bytes), L = layout(model.cfg), P = meta.prompt.length, N = 2, TASK = { prompt: meta.prompt, temp: 0, seed: 7, n: N };
let t = Date.now(); const mc = commitModel(meta, bytes); console.log('weights root', hex(mc.tree.root).slice(0, 16), (Date.now() - t) / 1000, 's');
const ref = new Referee({ cfg: meta.cfg, tensors: meta.tensors }, mc.tree.root);
t = Date.now(); const h = generate(model, meta.prompt, { n: N }); const H = new Prover('honest', meta, bytes, mc, h.claim, h.trace); console.log('honest', h.claim.tokens, (Date.now() - t) / 1000, 's', 'checkpoints', h.trace.length);
const rf = JSON.parse(readFileSync(dir + '/ref.json', 'utf8')).greedy; console.log('matches reference tokens:', rf.tokens.slice(0, N).join() === h.claim.tokens.join());
let bad = 0, n = 0;
for (const pos of [0, 11, P - 1 + N - 1]) for (const kind of ['x0', ...LAYER_KINDS, 'hf', 'logits', 'tok']) for (const layer of LAYER_KINDS.includes(kind) ? [0, 23] : [0]) {
  const g = L.index(pos, kind, layer), size = L.size[kind];
  for (const e of [...new Set([0, 1, 63, 64, size - 1, (size * 0.6) | 0])].filter((x) => x < size)) { const v = ref.recompute(H, H.claim, g, e); n++; if (!Object.is(Math.fround(v), H.trace[g][e])) { bad++; if (bad < 10) console.log('mismatch', pos, kind, layer, e, v, H.trace[g][e]); } }
}
console.log(bad ? `FAIL ${bad}/${n}` : `PASS referee recomputes ${n} elements of all kinds bit-exactly on qwen2`);
const b2 = bytes.slice(); const tt = meta.tensors.find((x) => x.name === 'blk.12.attn_k.weight'); b2[tt.offset + 7 * (tt.cols / 32) * 34 + 5] ^= 1;
t = Date.now(); const c = generate(loadModel(meta, b2), meta.prompt, { n: N }); const C = new Prover('cheater', meta, bytes, mc, c.claim, c.trace); console.log('cheater', c.claim.tokens, (Date.now() - t) / 1000, 's');
for (const [A, B] of [[H, C], [C, H]]) { const r = ref.arbitrate(A, B, TASK); console.log('verdict', r.loser, r.why, JSON.stringify(r.at && { kind: r.at.kind, pos: r.at.pos, layer: r.at.layer, e: r.at.e }), r.ms, 'ms', (r.stats.bytes / 1024).toFixed(1), 'KB'); }
