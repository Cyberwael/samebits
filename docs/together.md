# samebits together: one model, split across devices

`together.html` runs one language model across several browsers. Each device runs a contiguous slice of the transformer's layers on its own GPU (WebGPU) and passes its hidden state to the next device over a direct WebRTC data channel. The output is checked against a reference computed on a single machine, and it is **bit-identical**.

## Why that is not obvious

Pipeline parallelism (splitting layers across machines) is old: Petals, exo and others do it. But on mixed hardware the result usually changes. Floating-point results depend on operation order, fused multiply-add, reduction trees and the exact `exp`/`rsqrt` implementations, all of which differ between GPU vendors and drivers. A layer computed on an Apple GPU and the next on an NVIDIA GPU gives a third answer, different from both all-Apple and all-NVIDIA.

samebits defines its arithmetic op by op (see [how-it-works.md](how-it-works.md)), so layer *l* computed anywhere gives the same 32-bit floats. The hand-off between devices is then invisible: the split run equals the single-machine run, and anyone can check it.

## How a run works

1. The first device opens the page and becomes the **host**. It gets a room id from the public PeerJS signaling server and shows a QR code and a link.
2. Other devices open the link and connect to the host directly (WebRTC; the signaling server only helps them find each other).
3. When the host presses **Run**, it splits the layers evenly: with `k` devices, device `i` runs layers `round(i·L/k)` to `round((i+1)·L/k)`.
4. Each device downloads **only the tensors of its own layers** from Hugging Face, with HTTP Range requests on the original GGUF file (the embedding table goes to the first device, the output head to the last). It builds a GPU engine for those layers only.
5. For every position, the host embeds the token, runs its layers and sends the 576-float (SmolLM2) or 896-float (Qwen2.5) hidden state to device 2, which runs its layers and sends the result on (through the host), and so on. The last device computes the logits, hashes them (SHA-256) and picks the next token (greedy).
6. The host compares each token and each logits hash with `models/<model>/ref.json`, computed by the plain-JavaScript reference engine.

## Tested

| Model | Split | Devices | Downloaded per device | Result |
|---|---|---|---|---|
| SmolLM2 135M | 15 + 15 layers | Apple GPU, two browser apps (via a shared store) | full | 24/24 tokens and logits identical |
| SmolLM2 135M | 15 + 15 layers | 2 × SwiftShader, headless Chrome, real WebRTC | 87 MB of 145 MB | 8/8 identical |
| Qwen2.5 0.5B | 12 + 12 layers | 2 × SwiftShader, headless Chrome, real WebRTC | 335 MB of 676 MB | 3/3 identical |

## Limits

- Greedy decoding only. The default prompt is checked against a stored reference; your own prompt gets a fingerprint instead (`src/tokenizer.js` encodes it, matching Hugging Face's tokenizers on our test strings).
- A split across different vendors (phone + PC) follows from the identical per-layer activations measured in `h5/` but has not been run yet.
- Every hop costs one network round trip per token, so speed is bounded by latency: about 2 tokens/s through a cloud store, much faster on a direct LAN link.
- The host relays every hidden state (star topology). A chain would halve the hops.
- No protection against a device that lies. That is what the refereed protocol in [`h5/`](../h5/) is for: it pins the first wrong value and names the device that produced it.
