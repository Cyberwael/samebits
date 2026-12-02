# Results and evidence

Raw lab notes and logs behind the numbers in the README. Dates are December 2026.

## Cross-vendor bit-exactness, full model (1 Dec 2026)

Each cell: number of tokens whose *entire* logit vector (49,152 or 151,936 floats) is bit-identical to the plain-JavaScript reference. 24 greedy + 24 sampled (seed 7) = 48.

| Model | SwiftShader | Apple GPU, Metal 3 (Mac, Chrome 156) | NVIDIA RTX 5070 (Windows, Chrome 158) | Qualcomm Adreno 8xx (Android, Chrome 158) |
|---|---|---|---|---|
| SmolLM2 135M | 48/48 | 48/48, 213 tok/s | 48/48, 203 tok/s | 48/48, 49 tok/s |
| Qwen2.5 0.5B Instruct | 6/6 (short run) | 48/48, 113 tok/s | 48/48, 141 tok/s | 48/48, 25 tok/s |

Source: [lab-notes-2026-12-01.fr.md](lab-notes-2026-12-01.fr.md), section 6 (French).

## Why it is needed: off-the-shelf engines diverge

- Native llama.cpp, same GGUF (Qwen2.5 0.5B Q8_0), same prompt and seed, ARM (Mac) vs x86 AVX-512: greedy text identical for 454 characters, then diverges; sampled text diverges from the 5th word. Raw outputs: [llamacpp-native/](llamacpp-native/).
- llama.cpp compiled to WebAssembly (wllama) was identical across ARM and x86 in 12/12 runs; WebGPU via the same library diverged between Apple and NVIDIA. Lab notes, sections 3–4.
- Kernel bench B1 (4096×4096 mat-vec): Apple's compiler contracts a*b+c into FMA (3,000+ wrong values); with the anti-fusion barrier, exact on SwiftShader, NVIDIA and Apple. Lab notes, section 5.

## Same model as llama.cpp

Teacher-forced on llama.cpp's own text (Qwen2.5 0.5B): same top token on 39 of 40 positions; the one difference is a near-tie (logits 16.683 vs 16.629). Lab notes, section 6.

## Every intermediate activation (H5 traces)

SmolLM2 135M: Merkle roots over every intermediate vector of every layer of every token, identical on Apple GPU, NVIDIA RTX 5070 and the JS reference for 12 random tasks (up to 64 tokens, temperature 0 to 2) plus 3 earlier ones. Qwen2.5 0.5B traces were checked against the JS reference only. See [../h5/results_night.md](../h5/results_night.md).

## Split across devices (together.html)

Tested on 2 Apple GPU instances (two browser apps, same Mac, via a shared store) and on 2 SwiftShader browsers over real WebRTC. A split across *different* vendors (e.g. phone + PC) follows from the identical per-layer activations above but has not been run yet. Fingerprint check: "What is the capital of France?" on SmolLM2, 40 tokens, gives `aed048c669748e3d` on SwiftShader alone, split over two SwiftShader browsers, in the JS reference, and on an Apple GPU (Mac, Chrome, via examples/hello.html on the published site).
