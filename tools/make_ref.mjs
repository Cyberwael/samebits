// Build the reference: run the pure-JS RefEngine and record a hash of every logit vector.
// Usage: node tools/make_ref.mjs models/<name> 24
import { readFileSync, writeFileSync } from 'node:fs';
import { loadModel, RefEngine, detok, sample, hashF32, xorshift } from '../src/engine.js';
const [dir, nArg, modes = 'greedy,sampled'] = process.argv.slice(2); const N = +nArg;
const meta = JSON.parse(readFileSync(dir + '/model.json', 'utf8'));
const model = loadModel(meta, new Uint8Array(readFileSync(dir + '/weights.bin')));
const PROMPT = meta.prompt, out = {};
for (const name of modes.split(',')) {
  const temp = name === 'greedy' ? 0 : 1, t0 = Date.now();
  const e = new RefEngine(model); let logits; for (let i = 0; i < PROMPT.length; i++) logits = e.forward(PROMPT[i], i);
  const rnd = xorshift(7), toks = [], hs = []; let pos = PROMPT.length;
  for (let i = 0; i < N; i++) { hs.push((await hashF32(logits)).slice(0, 16)); const t = sample(logits, temp, rnd); toks.push(t); if (t === model.cfg.eos || i === N - 1) break; logits = e.forward(t, pos++); }
  out[name] = { tokens: toks, hashes: hs, text: detok(model.vocab, toks) };
  console.log(name, ((Date.now() - t0) / (PROMPT.length + toks.length) / 1000).toFixed(2), 's per pass', JSON.stringify(out[name].text), hs.slice(0, 3).join(' '));
}
writeFileSync(dir + '/ref.json', JSON.stringify(out));
