# samebits

![Same bits on Apple, NVIDIA, Qualcomm and the JavaScript reference](docs/img/social.png)

**Same model, same prompt, same bits. On every GPU.**

samebits runs a real language model (Qwen2.5 0.5B) in the browser on WebGPU. Every logit it computes is **bit-identical** on Apple, NVIDIA and Qualcomm GPUs, and identical to a reference written in plain JavaScript.

That's not "the same text most of the time" or "close within 1e-5". It's the same 151,936 floats per token, down to the last bit, on a MacBook, an RTX 5070 and an Android phone.

**[▶ Run it on your GPU](https://CyberWael.github.io/samebits/)**: one click, nothing to install. Then add your GPU to the results.

Other demos: [▶ catch a cheating AI](https://CyberWael.github.io/samebits/h5/demo/) · [▶ split one model across two devices](https://CyberWael.github.io/samebits/together.html) · [▶ is your GPU bit-exact?](https://CyberWael.github.io/samebits/bench/fma.html)

| GPU | Platform | Greedy, 24 tokens | Sampled (seed 7), 24 tokens | Greedy tok/s |
|---|---|---|---|---|
| Apple GPU (Mac) | macOS | ✅ 24/24 bit-identical | ✅ 24/24 | 113 |
| NVIDIA GeForce RTX 5070 | Windows | ✅ 24/24 | ✅ 24/24 | 141 |
| Qualcomm Adreno (Android) | Android | ✅ 24/24 | ✅ 24/24 | 25 |
| SwiftShader (CPU software GPU) | Linux, headless Chrome | ✅ (short runs) | ✅ (short runs) | — |

*"Bit-identical" means the SHA-256 of every logit vector (first 64 bits shown) equals the reference. Speeds include hashing every logit vector and reading it back to JavaScript, so they understate the engine. Raw notes: [results/](results/).*

## One model, split across your devices

**[▶ Open it on two devices](https://CyberWael.github.io/samebits/together.html)** (a laptop and a phone, two PCs, or just two tabs).

Each device runs a slice of the layers on its own GPU and hands its hidden state (576 floats, 2.3 KB) to the next device over a direct WebRTC link. Each device downloads only the weights of its own layers from Hugging Face. The words that come out are checked against the single-machine reference, and they match **bit for bit**. Every intermediate activation is already identical across Apple and NVIDIA GPUs (12/12 random tasks, see [results/](results/)), so the hand-off between devices changes nothing. Splits tested so far: two Apple GPU instances, and two software GPUs over real WebRTC; a phone + PC split is the next test.

| Split | Devices | Result |
|---|---|---|
| layers 1–15 / 16–30 | Apple GPU (Chrome tab) + Apple GPU (second browser app), via a shared store | ✅ 24/24 tokens and logits identical to one machine |
| layers 1–15 / 16–30 | two browsers, SwiftShader, real WebRTC | ✅ 8/8 identical, 87 MB downloaded per device instead of 145 MB |

Type your own prompt and the page gives the answer a **fingerprint** (SHA-256 of the exact logits behind every word). Ask *"What is the capital of France?"* to SmolLM2 and you get `aed048c669748e3d`: on one device, split across two, and in the plain-JavaScript reference. Anyone, anywhere, gets the same fingerprint.

Normally, splitting a model across different hardware gives you a third, slightly different answer. Here the hand-off is invisible, and anyone can check it.

## Is your GPU bit-exact? (bench)

[bench/fma.html](https://CyberWael.github.io/samebits/bench/fma.html) runs the core kernels of a language model (a 4,096 × 4,096 mat-vec in float and integer form, exp, rsqrt) on your GPU and compares every value with an exact reference. It shows the one problem that started this project: Apple's shader compiler fuses `a*b+c` into a single FMA, so the same WGSL gives different bits on Apple than on NVIDIA, until the anti-fusion barrier is added.

## Use it in your app

No server, no install, no build step. One ES module:

```html
<script type="module">
  import { load } from './src/samebits.js';
  const ai = await load({ model: 'smol' });            // or 'qwen'; weights stream from Hugging Face, cached on the device
  const { text, fingerprint } = await ai.generate('What is the capital of France?');
  console.log(text, fingerprint);                      // fingerprint: aed048c669748e3d, on every GPU
</script>
```

Full example: [examples/hello.html](examples/hello.html). The fingerprint is a SHA-256 over the exact logits behind every word, so two users can prove they got the same answer from the same model without sending the answer.

## Status: a research prototype, free to reuse

This is a finished experiment, not a maintained product. Everything is Apache-2.0: take the engine, the tokenizer, the split page or the referee and build on it. What is most reusable:

- `src/engine.js` + `src/gpu.js`: a fully specified f32 arithmetic for LLM inference and the WGSL kernels that reproduce it on any WebGPU GPU (the anti-fusion barrier, fixed reductions, hand-written exp/rsqrt).
- `src/tokenizer.js`: a small byte-level BPE tokenizer for SmolLM2 and Qwen2.5, checked against Hugging Face `tokenizers`.
- `together.html`: pipeline-split inference over WebRTC where each device downloads only its own layers.
- `h5/`: commitments over every intermediate activation and a referee that names a cheating prover by recomputing one value.

Issues and pull requests are welcome, but answers may be slow.

## Why this matters

Run the same model on two machines today and you get two slightly different answers. Floating-point math depends on operation order, and every GPU, driver and shader compiler picks its own. The differences are tiny, but they compound. In our tests, native llama.cpp on ARM and x86 gave different greedy text after a few hundred characters, and different sampled text from the fifth word.

If the bits are the same everywhere, you get things that otherwise don't work:

- **Verifiable outputs.** Anyone can re-run a generation on their own hardware and check it exactly. No trust, no tolerance threshold.
- **Replays and lockstep multiplayer.** Games and simulations with AI characters can ship only the inputs and the seed, and every client computes the same thing.
- **Reproducible evals.** A benchmark run is a hash you can compare, not a number that drifts with the hardware.
- **Tiny shareable generations.** A prompt, a seed and a model hash are enough to reproduce an output exactly, anywhere.

## How it works

samebits defines the arithmetic itself, operation by operation, in IEEE single precision. It then makes sure no GPU can deviate from it.

1. **An anti-fusion barrier.** Apple's shader compiler fuses `a*b+c` into one fused multiply-add (one rounding instead of two). NVIDIA's, in our tests, doesn't. That alone breaks bit-exactness. Every floating-point result goes through
   ```wgsl
   fn h(v: f32) -> f32 { return bitcast<f32>(bitcast<u32>(v) ^ Z[0]); }  // Z[0] == 0, read from a buffer
   ```
   The compiler can't prove `Z[0]` is zero, so it can't fuse or reorder across it. At run time it's a no-op.
2. **Fixed reduction trees.** Every dot product uses 64 lanes with a strided loop, then a fixed binary tree. The order of additions is part of the spec, not left to the driver.
3. **Our own transcendental functions.** `exp`, `rsqrt` and reciprocal are written out as polynomials and Newton iterations built only from correctly rounded `+ − ×`. Built-in GPU math functions are only accurate to a few ULP, and vary by vendor.
4. **Exact dequantization.** Q8_0 weights are dequantized as `fround(q × d)`, which is exact.
5. **Rotary tables from + − × ÷ only.** RoPE tables are computed in double precision with hand-written `exp`/`sin`/`cos` series, then rounded once to f32. No `Math.sin`, whose results differ between JavaScript engines.
6. **Sampling in JavaScript.** Softmax, the xorshift RNG and the draw run on the CPU with the same arithmetic, so seeded sampling is reproducible too.
7. **A reference engine.** [`RefEngine`](src/engine.js) implements the same spec in ~150 lines of JavaScript with `Math.fround`. It's slow, but it's the ground truth the GPU is checked against.

The full write-up, including how we found the Apple FMA contraction, is in [docs/how-it-works.md](docs/how-it-works.md).

**Does it still compute the same model?** Yes. Against llama.cpp on the same GGUF, samebits picks the same top token on 39 of 40 positions. The one difference is a near-tie between two candidate tokens (logits 16.683 vs 16.629).

## Catch a cheating AI (h5/)

[![The referee catches the cheating server on an Apple GPU, in the browser](docs/img/catch-a-cheater.gif)](https://CyberWael.github.io/samebits/h5/demo/)

Because honest runs are bit-identical everywhere, two providers that disagree prove that at least one cheats. [`h5/`](h5/) turns that into a referee:

- Each provider commits to its whole computation: every intermediate vector of every layer, for every token, in one Merkle root, signed with its key.
- The referee walks both trees to the first differing value and recomputes that single value from proven inputs and one or two proven weight rows. **It holds no model weights and needs no GPU.**
- Tested between an Apple GPU and an RTX 5070: every cheater was caught at the exact altered value, including cheaters whose altered model wrote exactly the same text as the honest one. Judging took 0.5 to 166 ms. Details in [h5/results_night.md](h5/results_night.md), protocol in [h5/PROTOCOL.md](h5/PROTOCOL.md).

## Add your GPU

Open the [demo](https://CyberWael.github.io/samebits/) and click **Run on my GPU**. When it's done, click **Add my GPU to the results**. That opens a pre-filled issue. A GPU that *doesn't* match is the most interesting result of all: please report it.

Still untested: AMD, Intel, Mali, PowerVR, and Apple A-series in Safari. Firefox and Safari in general.

## Run it locally

```sh
git clone https://github.com/CyberWael/samebits && cd samebits
python3 -m http.server 8000        # then open http://localhost:8000
```

Rebuild the model files and the reference from a GGUF:

```sh
pip install gguf numpy
python3 tools/convert.py qwen2.5-0.5b-instruct-q8_0.gguf models/qwen2.5-0.5b "$(cat models/qwen2.5-0.5b/prompt.json)" <download url>
node tools/make_ref.mjs models/qwen2.5-0.5b 24      # pure JavaScript, takes a while
```

## Limitations

- Q8_0 weights only, llama and qwen2 architectures only, batch size 1, 256-token context.
- Built for exactness first. It is not yet as fast as optimized WebGPU engines, and nothing here is tuned per GPU.
- "Every GPU" means every GPU tested so far (see the table). The design should hold on any WebGPU implementation with IEEE-conformant f32 `+ − ×` and no flush-to-zero surprises. That's exactly what the crowd-sourced results are for.

## Prior art

The closest work is Gensyn's [Verde and RepOps](https://arxiv.org/abs/2502.19405) (2025): refereed delegation for ML, with operators made bitwise reproducible so a referee can recompute the first disputed operator. RepOps was shown on NVIDIA GPUs in CUDA (FP32). samebits does the same kind of thing across vendors (Apple, NVIDIA, Qualcomm) in the browser, for token-by-token generation.

Splitting a model across browser devices is not new either: [SwarmLLM / Pooled](https://github.com/Nehanth/pooled/wiki) runs much larger models (Qwen 27B across a MacBook and an iPhone) and is far faster. samebits does not compete on size or speed; what it adds is that the split result is bit-identical to one machine, which makes a participant's work checkable.

Deterministic inference is an active field more broadly. Thinking Machines showed that most serving nondeterminism comes from batch-size-dependent kernels. Recent papers obtain bit-identical results across NVIDIA GPU generations (ReproFuse), and across NVIDIA GPUs and x86/ARM CPUs using integer-only arithmetic (DetLLM). As far as we know, samebits is the first to show bit-identical LLM inference across GPU vendors (Apple, NVIDIA, Qualcomm; every intermediate activation checked on Apple and NVIDIA) inside the browser, with zero install, plus a crowd-sourced way to check it. If you know of earlier work, please open an issue: we'll gladly cite it.

## License

Apache-2.0. Models: Qwen2.5 0.5B Instruct (© the Qwen team) and SmolLM2 135M Instruct (© Hugging Face), both Apache-2.0. The weights are downloaded directly from Hugging Face and are not redistributed here; the tokenizer vocabularies and merges in `models/*/` are derived from those models under the same license (see [NOTICE](NOTICE)).
