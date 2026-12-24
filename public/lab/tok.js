// Byte-level BPE tokenizer for SmolLM2 (GPT-2 style, digits split individually).
(function (root) {
  function bytesToUnicode() {
    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    const enc = {}, dec = {};
    bs.forEach((b, i) => { enc[b] = String.fromCharCode(cs[i]); dec[String.fromCharCode(cs[i])] = b; });
    return { enc, dec };
  }
  const PRE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class Tokenizer {
    constructor(data) {
      this.vocab = data.vocab;
      this.ids = new Map();
      data.vocab.forEach((t, i) => { if (t != null) this.ids.set(t, i); });
      this.ranks = new Map();
      data.merges.forEach((m, i) => this.ranks.set(m, i));
      this.special = data.special;
      const names = Object.keys(data.special).sort((a, b) => b.length - a.length)
        .map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
      this.specialRe = new RegExp('(' + names.join('|') + ')');
      const bu = bytesToUnicode(); this.benc = bu.enc; this.bdec = bu.dec;
      this.cache = new Map();
      this.utf8 = new TextEncoder();
    }
    bpe(word) {
      if (this.cache.has(word)) return this.cache.get(word);
      let parts = Array.from(word);
      while (parts.length > 1) {
        let best = -1, bestRank = Infinity;
        for (let i = 0; i < parts.length - 1; i++) {
          const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
          if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
        }
        if (best < 0) break;
        const a = parts[best], b = parts[best + 1], out = [];
        for (let i = 0; i < parts.length; i++) {
          if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { out.push(a + b); i++; }
          else out.push(parts[i]);
        }
        parts = out;
      }
      const ids = parts.map(p => this.ids.get(p));
      this.cache.set(word, ids);
      return ids;
    }
    encodeText(text) {
      const out = [];
      // Digits pre-tokenizer: every digit is isolated, then the byte-level regex runs on each piece.
      const pieces = text.split(/(\p{Nd})/u).filter(s => s.length);
      for (const piece of pieces) {
        for (const m of piece.matchAll(PRE)) {
          const bytes = this.utf8.encode(m[0]);
          let s = '';
          for (const b of bytes) s += this.benc[b];
          for (const id of this.bpe(s)) out.push(id);
        }
      }
      return out;
    }
    encode(text) {
      const out = [];
      for (const seg of text.split(this.specialRe)) {
        if (!seg) continue;
        if (seg in this.special) out.push(this.special[seg]);
        else out.push(...this.encodeText(seg));
      }
      return out;
    }
    tokenBytes(id) {
      const t = this.vocab[id];
      if (t == null) return new Uint8Array(0);
      if (id < 17) return this.utf8.encode(t);
      return Uint8Array.from(Array.from(t), c => this.bdec[c] ?? 63);
    }
    // Readable label for a single token, used on chips in the visuals.
    label(id) {
      return new TextDecoder().decode(this.tokenBytes(id));
    }
    decode(ids) {
      const parts = ids.map(i => this.tokenBytes(i));
      const n = parts.reduce((a, p) => a + p.length, 0), buf = new Uint8Array(n);
      let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
      return new TextDecoder().decode(buf);
    }
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = { Tokenizer };
  else root.Tokenizer = Tokenizer;
})(typeof self !== 'undefined' ? self : this);
