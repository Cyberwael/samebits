# How samebits gets the same bits on every GPU

## The problem

Floating-point addition isn't associative: `(a + b) + c` and `a + (b + c)` can differ in the last bit. A language model does billions of these operations per token. Every engine, driver and shader compiler is free to choose the order of the additions, fuse a multiply and an add into one instruction, or use a slightly different `exp`. The results are all "correct" to within a few ULP, and all different.

For one token the difference is invisible. But generation is a feedback loop: each token is fed back as input. A last-bit difference eventually flips a near-tie between two candidate tokens, and from then on the two machines write different texts.

We measured it before starting. Native llama.cpp, same GGUF (Qwen2.5 0.5B Q8_0), same prompt, same seed:

| | ARM (Apple) vs x86 |
|---|---|
| Greedy | identical text for 454 characters, then diverges |
| Sampled | diverges at the 5th word |

llama.cpp compiled to WebAssembly and run on the CPU was bit-identical across ARM and x86 in 12 of 12 comparisons, because wasm pins IEEE semantics and the instruction order. But that's CPU speed. On WebGPU, an off-the-shelf approach diverged between Apple and NVIDIA.

## Step 1: find what each GPU actually does

Before writing an engine, we wrote a kernel bench: small WGSL kernels (dot products, `exp`, normalization, softmax) whose outputs are hashed and compared across devices.

The finding: **on Apple GPUs, the shader compiler contracts `a * b + c` into a fused multiply-add**, with a single rounding. WGSL allows this. NVIDIA, Qualcomm Adreno and SwiftShader didn't do it in our tests. So the same WGSL source produced different bits on a Mac than on an RTX card.

## Step 2: the anti-fusion barrier

The fix has to stop the compiler from fusing, without costing anything at run time:

```wgsl
@group(0) @binding(9) var<storage, read> Z: array<u32>;   // Z[0] is always 0
fn h(v: f32) -> f32 { return bitcast<f32>(bitcast<u32>(v) ^ Z[0]); }
```

`h(x)` returns `x`. But the value of `Z[0]` comes from a buffer, so the compiler can't know it's zero. It must materialize the rounded result of `x` before the XOR, and can't fuse across it. Every floating-point operation in samebits is wrapped: `h(h(a * b) + c)`.

With the barrier, the Mac matched NVIDIA and SwiftShader bit for bit on every kernel, and the full model then matched on Adreno too.

## Step 3: remove every other degree of freedom

The barrier fixes rounding points. The rest of the spec fixes everything else:

- **Reduction order.** A matrix-vector product row is computed by 64 lanes. Lane `l` sums columns `l, l+64, l+128, …` in order, then the 64 partial sums are combined in a fixed binary tree in workgroup memory. The order never depends on the GPU's subgroup size or scheduling.
- **No built-in transcendental functions.** WGSL's `exp`, `inverseSqrt` and division are only specified to a few ULP, and implementations differ. samebits uses:
  - `pexp`: range reduction to `2^n · e^r`, then a degree-6 polynomial in Horner form;
  - `recip` and `rsqrt`: a bit-trick initial guess, then 4 Newton iterations;
  all made of `+ − ×`, which IEEE requires to be correctly rounded.
- **Exact dequantization.** Q8_0 stores 32 int8 values and one f16 scale per block. `q × d` with `q` an integer below 128 and `d` an f16 is exact in f32. Nothing to round.
- **RoPE tables.** Rotation angles need `exp`, `sin` and `cos`, which differ between JavaScript engines too. The tables are computed in double precision with hand-written series using only `+ − × ÷`, then rounded to f32 once. `ln(base)` is a hard-coded constant.
- **Embedding lookup and sampling on the CPU.** The input embedding row is dequantized in JavaScript. The sampler (temperature, softmax with our own double-precision `exp`, xorshift RNG) also runs in JavaScript. Both are deterministic in every engine.
- **Attention softmax.** One lane computes max and sum sequentially over positions. It's slow for long contexts, but the order is fixed.

## Step 4: a reference that isn't a GPU

`RefEngine` in [`src/engine.js`](../src/engine.js) is the same spec written in plain JavaScript, with `Math.fround` after every operation. It's the ground truth: `tools/make_ref.mjs` runs it and records a SHA-256 for each logit vector. The GPU engine is correct only if every hash matches.

Results, Qwen2.5 0.5B, 24 greedy and 24 sampled tokens:

| Device | Matches | Greedy tok/s | Sampled tok/s |
|---|---|---|---|
| Apple GPU (Mac) | 48 / 48 | 113 | 64 |
| NVIDIA GeForce RTX 5070 | 48 / 48 | 141 | 52 |
| Qualcomm Adreno | 48 / 48 | 25 | 12 |
| SwiftShader | 48 / 48 | — | — |

SmolLM2 135M (llama architecture) was also 48/48 on the same devices. Speeds include hashing and reading back all 151,936 logits for every token.

## Does it still compute the right model?

Exactness is only useful if the numbers are also the model's numbers. Compared with llama.cpp on the same GGUF, samebits picks the same most-likely token on 39 of 40 positions. The one difference is a near-tie between two candidates, 16.683 vs 16.629. That's the scale of difference between any two correct engines, and it's why fixing the spec matters.

## What's next

- More architectures and quantization formats (Q4_0 is the obvious next one).
- Speed: fusing kernels, keeping logits on the GPU when they don't need checking, subgroup-free tiling.
- Many more GPUs. That's the part you can help with: run the demo and report your result.
