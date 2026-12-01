# Convert a GGUF (Q8_0) into the samebits layout: model.json (config, tokenizer, tensor table)
# and weights.bin (compact copy). Usage: python3 convert.py model.gguf outdir '[prompt token ids]' [download url]
import sys, json, os, numpy as np
from gguf import GGUFReader
src, outdir, prompt = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
url = sys.argv[4] if len(sys.argv) > 4 else None
r = GGUFReader(src); f = r.fields
def val(k):
    fld = f[k]; v = fld.parts[fld.data[0]]; return v.tolist()
arch = bytes(f['general.architecture'].parts[f['general.architecture'].data[0]]).decode()
A = arch + '.'
T = {t.name: t for t in r.tensors}
tied = 'output.weight' not in T or np.asarray(T['output.weight'].data).tobytes() == np.asarray(T['token_embd.weight'].data).tobytes()
emb = 'output.weight' if 'output.weight' in T else 'token_embd.weight'
nl = val(A + 'block_count')[0]
cfg = dict(arch=arch, n_layer=nl, n_embd=val(A + 'embedding_length')[0], n_ff=val(A + 'feed_forward_length')[0],
           n_head=val(A + 'attention.head_count')[0], n_head_kv=val(A + 'attention.head_count_kv')[0], head_dim=64,
           n_vocab=len(f['tokenizer.ggml.tokens'].data), rope_base=float(val(A + 'rope.freq_base')[0]),
           eps=float(np.float32(val(A + 'attention.layer_norm_rms_epsilon')[0])), rope_neox=(arch == 'qwen2'),
           eos=val('tokenizer.ggml.eos_token_id')[0], emb_tensor=emb, out_tensor=emb)
assert tied, 'untied input/output embeddings are not supported yet'
assert cfg['n_embd'] // cfg['n_head'] == 64
names = [emb] + [f'blk.{l}.{n}' for l in range(nl) for n in ['attn_norm.weight', 'attn_q.weight', 'attn_q.bias', 'attn_k.weight', 'attn_k.bias', 'attn_v.weight', 'attn_v.bias', 'attn_output.weight', 'ffn_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight']] + ['output_norm.weight']
names = [n for n in names if n in T]
toks = f['tokenizer.ggml.tokens']; vocab = [bytes(toks.parts[i]).decode('utf-8', 'replace') for i in toks.data]
os.makedirs(outdir, exist_ok=True); meta = []; off = 0
with open(os.path.join(outdir, 'weights.bin'), 'wb') as w:
    for n in names:
        t = T[n]; raw = np.asarray(t.data).tobytes(); cols = int(t.shape[0]); rows = int(t.shape[1]) if len(t.shape) > 1 else 1
        assert t.tensor_type.name in ('Q8_0', 'F32'), (n, t.tensor_type.name)
        meta.append(dict(name=n, type=t.tensor_type.name, rows=rows, cols=cols, offset=off, nbytes=len(raw), src=int(t.data_offset)))
        w.write(raw); off += len(raw); pad = (-off) % 16; w.write(b'\0' * pad); off += pad
json.dump(dict(cfg=cfg, prompt=prompt, tensors=meta, vocab=vocab, file=dict(name=os.path.basename(src), size=os.path.getsize(src), url=url), compact_size=off), open(os.path.join(outdir, 'model.json'), 'w'))
print(cfg, off)
