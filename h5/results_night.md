# H5 results on real hardware (night of 1-2 Dec 2026), SmolLM2 135M Q8_0

| Test | Referee device | Provers | Verdict | Located at | Verdict compute | Total |
|---|---|---|---|---|---|---|
| greedy n=3, honest vs flipped ffn_down[9] row 40 | Apple (Mac) | NVIDIA vs NVIDIA | cheater loses | xo, pos 0, layer 9, elem 40 | 3.1 ms | 9.9 s |
| same, after page reloads (runs recomputed) | NVIDIA (PC) | Apple vs NVIDIA | cheater loses | same | 1.7 ms | 16.0 s |
| sampled n=8, attn_q[0] row 5 | Apple | Apple vs NVIDIA | cheater loses | q, pos 0, layer 0, elem 5 | 1.1 ms | 37.2 s |
| sampled n=8, token_embd row 1653 (tied with output) | Apple | NVIDIA vs Apple | cheater loses | logits, pos 0, elem 1653 | 0.9 ms | 15.2 s |
| sampled n=8, ffn_norm[15] one byte (diff ~5e-10) | Apple | Apple vs NVIDIA | cheater loses | h2, pos 0, layer 15, elem 7 | 1.2 ms | 13.6 s |
| sampled n=8, ffn_up[29] row 777 | Apple | NVIDIA vs Apple | cheater loses | u, pos 0, layer 29, elem 777 | 1.2 ms | 11.8 s |
| sampled n=8, wrong seed (different text) | Apple | Apple vs NVIDIA | cheater loses | tok, pos 23 | 28.8 ms | 12.7 s |
| sampled n=8, attn_v[3] row 2, cheater on Apple | NVIDIA | NVIDIA vs Apple | cheater loses | v, pos 0, layer 3, elem 2 | 0.5 ms | 38.0 s |
| sampled n=8, honest Apple vs honest NVIDIA | Apple | Apple vs NVIDIA | agree | — | 0.1 ms | 3.8 s |

Trace roots: greedy n=3 3ebee4be… (8350 checkpoints) and sampled n=8 seed 42 f29152e2… (10020 checkpoints): identical on Apple GPU, NVIDIA RTX 5070 and the JS reference.
4 of the 6 weight cheaters produce exactly the honest text. Totals are dominated by store round trips (~2.5 s each); referee reads ~0.6-1 MB, mostly the leaves.

## Referee WITHOUT weights (21:26): same 6 cheaters + honest pair, all verdicts correct
The referee loads only model.json (shapes + tokenizer) and the published model root. Weight rows come from the provers with Merkle proofs.
| Cheat | Referee | Located at | Weight rows fetched | Verdict compute | Total |
|---|---|---|---|---|---|
| attn_q[0] row 5 | Apple | q, pos 0, l 0, e 5 | 2 | 2.4 ms | 34.9 s |
| token_embd row 1653 | Apple | logits, pos 0, e 1653 | 1 | 2.2 ms | 17.1 s |
| ffn_norm[15] 1 byte | Apple | h2, pos 0, l 15, e 7 | 1 | 2.4 ms | 16.6 s |
| ffn_up[29] row 777 | Apple | u, pos 0, l 29, e 777 | 1 | 1.6 ms | 16.6 s |
| wrong seed | Apple | tok, pos 23 | 0 | 21 ms | 14.7 s |
| attn_v[3] row 2 (cheater on Apple) | NVIDIA | v, pos 0, l 3, e 2 | 1 | 1.2 ms | 31.6 s |
| honest vs honest | NVIDIA | agree, text verified | 0 | 0.5 ms | 8.8 s |
Claim-to-trace token binding added (each claim's text must equal the tok checkpoints of its own trace).

## After the independent review fixes (21:45), hardware re-run: 9/9 correct
Same 6 cheaters + honest pair (agree), plus: a prover that is not there ("ghost") loses with "no finished trace"; a trace made for another task loses with "claim does not fit the task". Referee holds no weights; task fixed by the referee; model id commits to weights + cfg + tensor table.
Local suite t_game.mjs: 39 checks ALL PASS. Reviewer's attack scripts re-run: oversized chunk, refusing prover, malformed answers -> the attacker loses.
Known limitation (C3): the shared store used tonight has no per-writer authentication, so a party able to write as another worker could impersonate it. Real deployments need signed commitments (each prover signs its trace root and answers).

## Longer run (21:57): 32 words, temp 0.8, seed 2026
Trace root 140bb926… over 18,036 checkpoints: identical on Apple GPU, NVIDIA RTX 5070 and JS reference. Cheater (attn_output[20] row 100, one byte) writes the same 32 words.
## Single-tab demo flow (jobs/demo_check.js = public demo logic) on both GPUs: 4/4 cheats caught on Apple and on NVIDIA; judging 1.5-166 ms, 13-202 KB received, referee holds no weights.
