// JS reference trace root for given params (to compare with GPU workers).
import { readFileSync } from 'node:fs';
import { loadModel } from './engine.js';
import { generate } from './trace.js';
import { vecTree, buildTree, hex } from './merkle.js';
const [n, temp, seed] = process.argv.slice(2).map(Number), dir = process.env.MODEL_DIR || new URL('../models/smollm2-135m', import.meta.url).pathname;
const meta = JSON.parse(readFileSync(dir + '/model.json', 'utf8')), model = loadModel(meta, new Uint8Array(readFileSync(dir + '/weights.bin')));
const t0 = Date.now(), { claim, trace } = generate(model, meta.prompt, { n, temp, seed });
console.log(JSON.stringify({ n, temp, seed, tokens: claim.tokens, root: hex(buildTree(trace.map((v) => vecTree(v).root)).root), checkpoints: trace.length, s: (Date.now() - t0) / 1000 }));
