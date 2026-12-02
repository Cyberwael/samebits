// Checks src/tokenizer.js against token ids produced by Hugging Face `tokenizers` (fixtures/), for both models.
import { readFileSync } from 'node:fs';
import { Tokenizer } from '../src/tokenizer.js';
const R = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), 'utf8'));
const texts = R('fixtures/tokenizer_texts.json'); let fail = 0;
for (const [dir, fx] of [['smollm2-135m', 'tokenizer_smollm2.json'], ['qwen2.5-0.5b', 'tokenizer_qwen2.json']]) {
  const meta = R(`../models/${dir}/model.json`), mg = R(`../models/${dir}/merges.json`), ref = R('fixtures/' + fx), tk = new Tokenizer(meta.vocab, mg.merges, mg.pre);
  texts.forEach((t, i) => { const ok = JSON.stringify(tk.encode(t)) === JSON.stringify(ref[i]); if (!ok) { fail++; console.log('FAIL', dir, JSON.stringify(t)); } });
  console.log(`${dir}: ${texts.length} strings checked`);
}
if (fail) { console.log(fail + ' failures'); process.exit(1); } console.log('tokenizer: all match Hugging Face tokenizers');
