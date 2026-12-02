// Byte-level BPE tokenizer (GPT-2 style), enough to encode prompts for SmolLM2 and Qwen2.5.
// merges.json comes from the model's GGUF (tokenizer.ggml.merges); `pre` selects the pre-tokenizer, as in llama.cpp.
const BYTE_TO_CHAR = (() => {
  const bs = [], cs = [];
  for (let i = 33; i <= 126; i++) bs.push(i); for (let i = 161; i <= 172; i++) bs.push(i); for (let i = 174; i <= 255; i++) bs.push(i);
  cs.push(...bs); let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const m = new Array(256); bs.forEach((b, i) => { m[b] = String.fromCharCode(cs[i]); }); return m;
})();
const PRE = {
  // SmolLM: every digit alone, then the GPT-2 pattern.
  smollm: [/\p{N}/gu, /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu],
  qwen2: [/(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu],
  gpt2: [/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu],
};
// Split text with one regex, keeping the text between matches as pieces too (like llama.cpp's regex split).
function splitBy(re, s) {
  const out = []; let last = 0; re.lastIndex = 0;
  for (const m of s.matchAll(re)) { if (m.index > last) out.push(s.slice(last, m.index)); if (m[0].length) out.push(m[0]); last = m.index + m[0].length; }
  if (last < s.length) out.push(s.slice(last)); return out;
}
export class Tokenizer {
  constructor(vocab, merges, pre = 'gpt2') {
    this.vocab = vocab; this.id = new Map(vocab.map((t, i) => [t, i]));
    this.rank = new Map(merges.map((m, i) => [m, i])); this.res = PRE[pre] || PRE.gpt2; this.cache = new Map();
    this.special = vocab.filter((t) => /^<\|.*\|>$/.test(t)).sort((a, b) => b.length - a.length);
  }
  bpe(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let parts = [...word];
    for (;;) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) { const r = this.rank.get(parts[i] + ' ' + parts[i + 1]); if (r !== undefined && r < bestRank) { bestRank = r; best = i; } }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], next = [];
      for (let i = 0; i < parts.length; i++) { if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; } else next.push(parts[i]); }
      parts = next;
    }
    const ids = parts.map((p) => { const id = this.id.get(p); if (id === undefined) throw new Error('token not in vocabulary: ' + p); return id; });
    this.cache.set(word, ids); return ids;
  }
  encodeText(text) {
    let pieces = [text];
    for (const re of this.res) pieces = pieces.flatMap((p) => splitBy(re, p));
    const out = [], enc = new TextEncoder();
    for (const p of pieces) { const w = [...enc.encode(p)].map((b) => BYTE_TO_CHAR[b]).join(''); out.push(...this.bpe(w)); }
    return out;
  }
  // Special tokens written literally (such as <|im_start|>) become their own ids.
  encode(text) {
    const out = []; let rest = text;
    while (rest.length) {
      let at = -1, sp = null;
      for (const s of this.special) { const i = rest.indexOf(s); if (i >= 0 && (at < 0 || i < at)) { at = i; sp = s; } }
      if (at < 0) { out.push(...this.encodeText(rest)); break; }
      if (at > 0) out.push(...this.encodeText(rest.slice(0, at)));
      out.push(this.id.get(sp)); rest = rest.slice(at + sp.length);
    }
    return out;
  }
  chat(user) { return this.encode(`<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n`); }
}
