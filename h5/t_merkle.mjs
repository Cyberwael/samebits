import { sha256, hex, buildTree, proof, verifyProof, leafHash } from './merkle.js';
import crypto from 'node:crypto';
for (const n of [0, 1, 55, 56, 63, 64, 65, 1000]) { const d = crypto.randomBytes(n); if (hex(sha256(new Uint8Array(d))) !== crypto.createHash('sha256').update(d).digest('hex')) throw 'sha ' + n; }
for (const n of [1, 2, 3, 5, 7, 8, 13, 100]) { const L = [...Array(n)].map((_, i) => leafHash(new Uint8Array([i]))); const t = buildTree(L);
  for (let i = 0; i < n; i++) { if (!verifyProof(t.root, n, i, L[i], proof(t, i))) throw 'proof ' + n + ' ' + i; if (verifyProof(t.root, n, i, L[(i + 1) % n], proof(t, i)) && n > 1) throw 'bad accepted'; } }
let t0 = Date.now(); const b = new Uint8Array(65); for (let i = 0; i < 200000; i++) sha256(b); console.log('ok; 200k node hashes in', Date.now() - t0, 'ms');
