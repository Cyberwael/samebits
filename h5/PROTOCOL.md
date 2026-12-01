# H5 protocol: a referee that owns no model settles a dispute by recomputing one number

## Actors
- **Prover**: runs a generation (any engine implementing the samebits spec: JS reference, WebGPU on any vendor) and publishes a *claim*.
- **Challenger**: another prover (any vendor) that disagrees with the claim.
- **Referee**: a weak device (phone, browser tab). Has no weights. Knows only the public *model root*.

## Commitments
- **Model root** `R_W`: Merkle root over weight leaves, in tensor order. Q8_0 tensors: one leaf per row (raw GGUF bytes of the row: cols/32 blocks x 34 bytes). F32 tensors (norms, biases): one leaf per 16-float chunk.
- **Vector root**: Merkle root over 16-float chunks of the vector (f32 little-endian, last chunk zero-padded).
- **Trace**: the ordered list of all checkpoint vectors. Per position p:
  `x0` (embedding), then per layer l: `h q k v att xm h2 g u a xo`, then `hf logits tok`.
  `q,k` are after RoPE, `q,k,v` include bias. `tok` is a 1-element vector holding the chosen token id as f32 bits (u32).
  Checkpoint g depends only on checkpoints < g (and weights).
- **Trace root** `R_T`: Merkle root over the vector roots, in order.
- **Claim**: { model root, prompt tokens, temp, seed, n tokens, output tokens, trace root }.

Hashes: SHA-256. Leaf = H(0x00 || data). Node = H(0x01 || left || right). Odd node is promoted unchanged.

## Arbitration (certain)
1. Both parties publish trace roots. Equal → nothing to do.
2. Referee descends the trace tree: asks both for the two children of the current node, checks they hash to the parent, goes to the leftmost child that differs. Ends at the first differing checkpoint g.
3. Same descent inside the two vector trees of checkpoint g → first differing chunk, then first differing element e.
4. Referee asks either party for the inputs of element (g, e): the needed chunks of earlier checkpoints (with Merkle proofs against the trace root, which agrees on all leaves < g) and the needed weight rows (with proofs against R_W).
5. Referee recomputes element (g, e) with the spec arithmetic and compares. A party whose value differs loses. A party that fails a proof or doesn't answer loses.
Cost for the referee: O(log) hashes + one small computation (one dot product, one RMS norm, one attention head element, or one sampling step).

## Audit (probabilistic, single prover)
Referee samples k random (g, e) and runs step 4-5 against the prover alone. Catches a corrupted fraction f of elements with probability 1-(1-f)^k. Cheaper to set up, not certain.
