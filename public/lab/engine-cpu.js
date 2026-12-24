// Reference CPU engine for SmolLM2-135M (Llama architecture), int8 per-row weights.
// Exposes every internal the visuals need: per-head attention, MLP neurons, residual stream.
(function (root) {
  class CpuModel {
    constructor(man, blob, maxSeq = 1024) {
      const c = man.config;
      this.c = c; this.maxSeq = maxSeq;
      this.D = c.hidden_size; this.I = c.intermediate_size; this.L = c.num_hidden_layers;
      this.H = c.num_attention_heads; this.KV = c.num_key_value_heads; this.hd = this.D / this.H;
      this.V = c.vocab_size;
      const buf = blob.buffer, bo = blob.byteOffset;
      const T = {};
      for (const [k, t] of Object.entries(man.tensors)) {
        if (t.t === 'q8') T[k] = { rows: t.rows, cols: t.cols, q: new Int8Array(buf, bo + t.off, t.rows * t.cols), s: new Float32Array(buf, bo + t.soff, t.rows) };
        else T[k] = new Float32Array(buf, bo + t.off, t.n);
      }
      this.T = T;
      const kvd = this.KV * this.hd;
      this.kc = new Float32Array(this.L * maxSeq * kvd);
      this.vc = new Float32Array(this.L * maxSeq * kvd);
      this.invf = new Float32Array(this.hd / 2);
      for (let i = 0; i < this.hd / 2; i++) this.invf[i] = Math.pow(c.rope_theta, -2 * i / this.hd);
      this.pos = 0;
    }
    reset() { this.pos = 0; }
    matvec(W, x, y, acc) {
      const { rows, cols, q, s } = W;
      for (let r = 0; r < rows; r++) {
        let sum = 0; const o = r * cols;
        for (let c = 0; c < cols; c++) sum += q[o + c] * x[c];
        y[r] = (acc ? y[r] : 0) + sum * s[r];
      }
    }
    rms(x, w, out) {
      let ss = 0; for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
      const k = 1 / Math.sqrt(ss / x.length + this.c.rms_norm_eps);
      for (let i = 0; i < x.length; i++) out[i] = x[i] * k * w[i];
    }
    // steer: optional [{layer, vec: Float32Array(D), alpha}] added to the residual after that layer.
    step(tok, steer) {
      const { D, I, L, H, KV, hd, V, T } = this, pos = this.pos, S = pos + 1, kvd = KV * hd;
      if (pos >= this.maxSeq) throw new Error('context full');
      const x = new Float32Array(D), xn = new Float32Array(D), qkv = new Float32Array(D + 2 * kvd);
      const ao = new Float32Array(D), gu = new Float32Array(2 * I), h = new Float32Array(I);
      const attn = new Float32Array(S * L * H), acts = new Float32Array(L * I), resid = new Float32Array((L + 1) * D);
      const E = T.embed, es = E.s[tok];
      for (let i = 0; i < D; i++) x[i] = E.q[tok * D + i] * es;
      const sc = new Float32Array(S), scale = 1 / Math.sqrt(hd), half = hd / 2;
      for (let l = 0; l < L; l++) {
        resid.set(x, l * D);
        this.rms(x, T[l + '.ln1'], xn);
        this.matvec(T[l + '.qkv'], xn, qkv, false);
        for (let hh = 0; hh < H + KV; hh++) {          // RoPE on q heads then k heads
          const o = hh * hd;
          for (let i = 0; i < half; i++) {
            const a = pos * this.invf[i], cs = Math.cos(a), sn = Math.sin(a);
            const x1 = qkv[o + i], x2 = qkv[o + i + half];
            qkv[o + i] = x1 * cs - x2 * sn; qkv[o + i + half] = x2 * cs + x1 * sn;
          }
        }
        const cb = (l * this.maxSeq + pos) * kvd;
        this.kc.set(qkv.subarray(D, D + kvd), cb);
        this.vc.set(qkv.subarray(D + kvd, D + 2 * kvd), cb);
        for (let hh = 0; hh < H; hh++) {
          const kh = Math.floor(hh / (H / KV)), qo = hh * hd;
          let mx = -Infinity;
          for (let p = 0; p < S; p++) {
            const ko = (l * this.maxSeq + p) * kvd + kh * hd;
            let d = 0; for (let i = 0; i < hd; i++) d += qkv[qo + i] * this.kc[ko + i];
            sc[p] = d * scale; if (sc[p] > mx) mx = sc[p];
          }
          let sum = 0; for (let p = 0; p < S; p++) { sc[p] = Math.exp(sc[p] - mx); sum += sc[p]; }
          for (let i = 0; i < hd; i++) ao[qo + i] = 0;
          for (let p = 0; p < S; p++) {
            const w = sc[p] / sum; attn[p * L * H + l * H + hh] = w;
            const vo = (l * this.maxSeq + p) * kvd + kh * hd;
            for (let i = 0; i < hd; i++) ao[qo + i] += w * this.vc[vo + i];
          }
        }
        this.matvec(T[l + '.o'], ao, x, true);
        this.rms(x, T[l + '.ln2'], xn);
        this.matvec(T[l + '.gu'], xn, gu, false);
        for (let i = 0; i < I; i++) { const g = gu[i]; h[i] = g / (1 + Math.exp(-g)) * gu[I + i]; }
        acts.set(h, l * I);
        this.matvec(T[l + '.down'], h, x, true);
        if (steer) for (const s of steer) if (s.layer === l) for (let i = 0; i < D; i++) x[i] += s.alpha * s.vec[i];
      }
      resid.set(x, L * D);
      this.rms(x, T.norm, xn);
      const logits = new Float32Array(V);
      this.matvec(E, xn, logits, false);
      this.pos++;
      return { logits, attn, acts, resid, pos };
    }
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = { CpuModel };
  else root.CpuModel = CpuModel;
})(typeof self !== 'undefined' ? self : this);
