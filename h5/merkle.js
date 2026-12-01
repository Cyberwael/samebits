// Portable SHA-256 and Merkle trees (synchronous, pure JS, identical in Node and browsers).
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);
const W = new Uint32Array(64);
export function sha256(data) { // data: Uint8Array -> Uint8Array(32)
  const n = data.length, total = ((n + 9 + 63) >> 6) << 6, m = new Uint8Array(total);
  m.set(data); m[n] = 0x80; const bits = n * 8; const dv = new DataView(m.buffer);
  dv.setUint32(total - 4, bits >>> 0); dv.setUint32(total - 8, Math.floor(bits / 4294967296));
  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a, h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  for (let o = 0; o < total; o += 64) {
    for (let i = 0; i < 16; i++) W[i] = dv.getUint32(o + i * 4);
    for (let i = 16; i < 64; i++) {
      const a = W[i - 15], b = W[i - 2];
      const s0 = ((a >>> 7) | (a << 25)) ^ ((a >>> 18) | (a << 14)) ^ (a >>> 3), s1 = ((b >>> 17) | (b << 15)) ^ ((b >>> 19) | (b << 13)) ^ (b >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7)), ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + K[i] + W[i]) | 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10)), mj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + mj) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    h0 = (h0 + a) | 0; h1 = (h1 + b) | 0; h2 = (h2 + c) | 0; h3 = (h3 + d) | 0; h4 = (h4 + e) | 0; h5 = (h5 + f) | 0; h6 = (h6 + g) | 0; h7 = (h7 + h) | 0;
  }
  const out = new Uint8Array(32), ov = new DataView(out.buffer);
  [h0, h1, h2, h3, h4, h5, h6, h7].forEach((v, i) => ov.setUint32(i * 4, v >>> 0));
  return out;
}
export const hex = (b) => [...b].map((x) => x.toString(16).padStart(2, '0')).join('');
export const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

export function leafHash(bytes) { const m = new Uint8Array(bytes.length + 1); m[0] = 0; m.set(bytes, 1); return sha256(m); }
export function nodeHash(l, r) { const m = new Uint8Array(65); m[0] = 1; m.set(l, 1); m.set(r, 33); return sha256(m); }

// A tree stores every level so that children and proofs can be served.
export function buildTree(leaves) { // leaves: array of 32-byte hashes
  if (leaves.length === 0) throw new Error('empty tree');
  const levels = [leaves];
  while (levels[levels.length - 1].length > 1) {
    const cur = levels[levels.length - 1], nxt = [];
    for (let i = 0; i < cur.length; i += 2) nxt.push(i + 1 < cur.length ? nodeHash(cur[i], cur[i + 1]) : cur[i]);
    levels.push(nxt);
  }
  return { levels, root: levels[levels.length - 1][0], n: leaves.length };
}
// Proof for leaf i: list of [siblingHash or null(promoted), isRight] from bottom to top.
export function proof(tree, i) {
  const path = [];
  for (let lv = 0; lv < tree.levels.length - 1; lv++) {
    const cur = tree.levels[lv], s = i ^ 1;
    path.push(s < cur.length ? [cur[s], (i & 1) === 0] : null);
    i >>= 1;
  }
  return path;
}
export function verifyProof(root, n, i, leaf, path) {
  // n is needed to know the shape; we recompute expected promotions.
  let h = leaf, len = n;
  for (const step of path) {
    const s = i ^ 1;
    if (s < len) { if (!step) return false; const [sib, sibIsRight] = step; if (sibIsRight !== ((i & 1) === 0)) return false; h = sibIsRight ? nodeHash(h, sib) : nodeHash(sib, h); }
    else if (step) return false;
    i >>= 1; len = Math.ceil(len / 2);
  }
  return len === 1 && eq(h, root);
}
// Children of node (level lv, index i) as seen from the top: level index counted from leaves.
export function children(tree, lv, i) { const below = tree.levels[lv - 1]; return [below[2 * i], 2 * i + 1 < below.length ? below[2 * i + 1] : null]; }

// ---------- vectors: f32 arrays chunked by 16 ----------
export const CHUNK = 16;
export function chunkBytes(vec, c) { // vec: Float32Array (or Uint32Array view); returns 64 bytes, zero padded
  const out = new Uint8Array(CHUNK * 4), src = new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength);
  out.set(src.subarray(c * CHUNK * 4, Math.min(src.length, (c + 1) * CHUNK * 4))); return out;
}
export function vecTree(vec) { const nc = Math.ceil(vec.length / CHUNK), L = []; for (let c = 0; c < nc; c++) L.push(leafHash(chunkBytes(vec, c))); return buildTree(L); }
