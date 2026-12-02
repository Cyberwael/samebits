// samebits: a small facade for apps. Loads a model (weights streamed from Hugging Face, cached on the device),
// generates greedily on WebGPU, and returns the text plus a fingerprint that is the same on every GPU.
//
//   import { load } from './src/samebits.js';
//   const ai = await load({ model: 'smol' });
//   const { text, fingerprint } = await ai.generate('What is the capital of France?');
import { loadModel, detok, hashF32 } from './engine.js';
import { GpuEngine } from './gpu.js';
import { Tokenizer } from './tokenizer.js';

const MODELS = { smol: { dir: 'models/smollm2-135m', cache: 'samebits-smollm2-135m-v1.bin' }, qwen: { dir: 'models/qwen2.5-0.5b', cache: 'samebits-qwen2.5-0.5b-v1.bin' } };

async function cached(name, size) { try { const f = await (await (await navigator.storage.getDirectory()).getFileHandle(name)).getFile(); return f.size === size ? new Uint8Array(await f.arrayBuffer()) : null; } catch { return null; } }
async function cache(name, bytes) { try { const w = await (await (await navigator.storage.getDirectory()).getFileHandle(name, { create: true })).createWritable(); await w.write(bytes); await w.close(); } catch {} }
async function download(meta, onProgress) {
  const r = await fetch(meta.file.url); if (!r.ok || !r.body) throw new Error('download failed: HTTP ' + r.status);
  const out = new Uint8Array(meta.compact_size), T = [...meta.tensors].sort((a, b) => a.src - b.src), rd = r.body.getReader(); let pos = 0, k = 0;
  for (;;) {
    const { done, value } = await rd.read(); if (done) break; const end = pos + value.length;
    while (k < T.length && T[k].src + T[k].nbytes <= pos) k++;
    for (let j = k; j < T.length && T[j].src < end; j++) { const t = T[j], a = Math.max(pos, t.src), b = Math.min(end, t.src + t.nbytes); if (b > a) out.set(value.subarray(a - pos, b - pos), t.offset + (a - t.src)); }
    pos = end; onProgress({ stage: 'download', loaded: pos, total: meta.file.size });
  }
  if (pos !== meta.file.size) throw new Error('download incomplete'); return out;
}

// Weights of a model in samebits' compact layout: from the device cache, or streamed from Hugging Face once.
export async function loadWeights(meta, cacheName, onProgress = () => {}) {
  let bytes = await cached(cacheName, meta.compact_size); if (!bytes) { bytes = await download(meta, onProgress); await cache(cacheName, bytes); }
  return bytes;
}

export async function load({ model = 'smol', base = new URL('..', import.meta.url).href, onProgress = () => {}, maxPos = 256 } = {}) {
  const M = MODELS[model]; if (!M) throw new Error('unknown model: ' + model);
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const dir = new URL(M.dir + '/', base).href;
  const [meta, mg] = await Promise.all([fetch(dir + 'model.json').then((r) => r.json()), fetch(dir + 'merges.json').then((r) => r.json())]);
  let bytes = await loadWeights(meta, M.cache, onProgress);
  const m = loadModel(meta, bytes); bytes = null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); if (!adapter) throw new Error('no WebGPU adapter');
  const lim = adapter.limits, dev = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 256 * 1024 * 1024), maxBufferSize: Math.min(lim.maxBufferSize, 512 * 1024 * 1024) } });
  const eng = await GpuEngine.create(dev, m, maxPos, (s) => onProgress({ stage: 'gpu', message: s }));
  const tok = new Tokenizer(meta.vocab, mg.merges, mg.pre), info = adapter.info || {};
  let busy = Promise.resolve();
  const generate = (prompt, { maxTokens = 40, onToken = () => {}, raw = false } = {}) => (busy = busy.then(async () => {
    const P = raw ? tok.encode(prompt) : tok.chat(prompt); if (P.length + maxTokens > maxPos) throw new Error('prompt too long');
    let logits; for (let i = 0; i < P.length; i++) logits = await eng.forward(P[i], i, i === P.length - 1);
    const toks = [], hashes = []; let pos = P.length;
    for (let i = 0; i < maxTokens; i++) {
      hashes.push((await hashF32(logits)).slice(0, 16));
      let b = 0; for (let j = 1; j < logits.length; j++) if (logits[j] > logits[b]) b = j;
      if (b === meta.cfg.eos) break; toks.push(b); onToken(detok(meta.vocab, toks));
      if (i === maxTokens - 1) break; logits = await eng.forward(b, pos++, true);
    }
    const d = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(hashes.join(','))));
    return { text: detok(meta.vocab, toks), tokens: toks, fingerprint: [...d.slice(0, 8)].map((x) => x.toString(16).padStart(2, '0')).join('') };
  }));
  return { generate, gpu: [info.vendor, info.architecture].filter(Boolean).join(' · '), model, encode: (s) => tok.encode(s) };
}
