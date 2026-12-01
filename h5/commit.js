// Commitments: model root over weights, trace root over checkpoints, and a Prover that answers referee queries.
import { buildTree, proof, leafHash, vecTree, chunkBytes, CHUNK, sha256 } from './merkle.js';

// ---------- model (weights) commitment ----------
// Leaves in meta.tensors order. Q8_0: one leaf per row (raw bytes). F32: one leaf per 16-float chunk.
export function weightLeafSpec(meta) {
  const spec = {}; let start = 0;
  for (const t of meta.tensors) {
    const q = t.type === 'Q8_0', rowBytes = q ? (t.cols / 32) * 34 : 0, count = q ? t.rows : Math.ceil((t.rows * t.cols) / CHUNK);
    spec[t.name] = { start, count, q, rowBytes, rows: t.rows, cols: t.cols, offset: t.offset };
    start += count;
  }
  return { spec, n: start };
}
export function weightLeafBytes(meta, bytes, ws, name, idx) {
  const s = ws.spec[name];
  if (s.q) return bytes.subarray(s.offset + idx * s.rowBytes, s.offset + (idx + 1) * s.rowBytes);
  const out = new Uint8Array(CHUNK * 4), from = s.offset + idx * CHUNK * 4, to = Math.min(s.offset + s.rows * s.cols * 4, from + CHUNK * 4);
  out.set(bytes.subarray(from, to)); return out;
}
export function commitModel(meta, bytes) {
  const ws = weightLeafSpec(meta), leaves = [];
  for (const t of meta.tensors) { const s = ws.spec[t.name]; for (let i = 0; i < s.count; i++) leaves.push(leafHash(weightLeafBytes(meta, bytes, ws, t.name, i))); }
  return { ws, tree: buildTree(leaves) };
}

// ---------- a prover: holds its trace and answers queries ----------
export class Prover {
  constructor(name, meta, bytes, modelCommit, claim, trace) {
    this.name = name; this.meta = meta; this.bytes = bytes; this.mc = modelCommit; this.claim = claim; this.trace = trace;
    this.vtrees = trace.map(vecTree);
    this.ttree = buildTree(this.vtrees.map((t) => t.root));
    this.claim = { ...claim, traceRoot: this.ttree.root, nCheckpoints: trace.length };
  }
  // trace tree node children: level counted from leaves (0 = vector roots)
  traceChildren(lv, i) { const b = this.ttree.levels[lv - 1]; return [b[2 * i], 2 * i + 1 < b.length ? b[2 * i + 1] : null]; }
  vecChildren(g, lv, i) { const b = this.vtrees[g].levels[lv - 1]; return [b[2 * i], 2 * i + 1 < b.length ? b[2 * i + 1] : null]; }
  chunk(g, c) { return chunkBytes(this.trace[g], c); }
  // full vector g with proof of its root in the trace tree
  vector(g) { return { bytes: new Uint8Array(this.trace[g].buffer.slice(this.trace[g].byteOffset, this.trace[g].byteOffset + this.trace[g].byteLength)), root: this.vtrees[g].root, proof: proof(this.ttree, g) }; }
  weight(name, idx) { const s = this.mc.ws.spec[name]; return { bytes: weightLeafBytes(this.meta, this.bytes, this.mc.ws, name, idx), proof: proof(this.mc.tree, s.start + idx) }; }
}

// ---------- model id: commits to the weights AND to the public metadata the referee relies on ----------
export function canonicalMeta(meta) {
  const cfg = {}; for (const k of Object.keys(meta.cfg).sort()) cfg[k] = meta.cfg[k];
  return JSON.stringify({ cfg, tensors: meta.tensors.map((t) => [t.name, t.type, t.rows, t.cols]) });
}
export function modelId(meta, weightsRoot) {
  const m = sha256(new TextEncoder().encode(canonicalMeta(meta))), buf = new Uint8Array(65);
  buf[0] = 2; buf.set(weightsRoot, 1); buf.set(m, 33); return sha256(buf);
}
