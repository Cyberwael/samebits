// The signed statement of a prover: "for this task, my whole trace commits to <traceRoot> and my text is <tokens>".
// Vectors, leaves and weight rows are all checked against roots, so signing this statement covers everything served later.
import { sha256, hex } from './merkle.js';
export function claimMessage({ prompt, n, temp, seed }, traceRoot, tokens, nCheckpoints) {
  const promptHash = hex(sha256(new TextEncoder().encode(JSON.stringify(prompt))));
  return JSON.stringify({ v: 'samebits-h5-claim-1', promptHash, n, temp, seed, traceRoot, tokens, nCheckpoints });
}
export async function verifyClaim(pubJwk, message, sigB64) {
  try {
    const key = await crypto.subtle.importKey('jwk', { ...pubJwk, ext: true }, { name: 'ECDSA', namedCurve: 'P-256' }, false, ['verify']);
    const sig = Uint8Array.from(atob(sigB64), (c) => c.charCodeAt(0));
    return await crypto.subtle.verify({ name: 'ECDSA', hash: 'SHA-256' }, key, sig, new TextEncoder().encode(message));
  } catch { return false; }
}
