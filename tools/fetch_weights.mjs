// Downloads a model's GGUF from Hugging Face once and writes models/<name>/weights.bin in samebits' compact layout
// (needed only by the Node tests and tools; the web pages stream the weights themselves).
// Usage: node tools/fetch_weights.mjs models/smollm2-135m
import { readFileSync, writeFileSync, existsSync, statSync } from 'node:fs';
const dir = process.argv[2] || 'models/smollm2-135m', meta = JSON.parse(readFileSync(dir + '/model.json', 'utf8')), out = dir + '/weights.bin';
if (existsSync(out) && statSync(out).size === meta.compact_size) { console.log(out + ' already there'); process.exit(0); }
const r = await fetch(meta.file.url); if (!r.ok) throw new Error('HTTP ' + r.status);
const buf = new Uint8Array(meta.compact_size), T = [...meta.tensors].sort((a, b) => a.src - b.src); let pos = 0, k = 0, last = 0;
for await (const value of r.body) {
  const end = pos + value.length;
  while (k < T.length && T[k].src + T[k].nbytes <= pos) k++;
  for (let j = k; j < T.length && T[j].src < end; j++) { const t = T[j], a = Math.max(pos, t.src), b = Math.min(end, t.src + t.nbytes); if (b > a) buf.set(value.subarray(a - pos, b - pos), t.offset + (a - t.src)); }
  pos = end; if (pos - last > 20e6) { last = pos; process.stdout.write(`\r${(pos / 1e6).toFixed(0)} / ${(meta.file.size / 1e6).toFixed(0)} MB`); }
}
if (pos !== meta.file.size) throw new Error('incomplete download: ' + pos);
writeFileSync(out, buf); console.log('\nwrote ' + out);
