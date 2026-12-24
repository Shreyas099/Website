// WebGPU engine for SmolLM2-135M. Hand-written WGSL kernels, one token per step,
// with the internals (attention per head, MLP neurons, residual stream) read back every step.
(function (root) {
  const WG = 64;
  const SRC = {
    embed: `
struct G { pos:u32, tok:u32, steerLayer:u32, steerAlpha:f32 }
@group(0) @binding(0) var<uniform> g:G;
@group(0) @binding(1) var<storage,read> W:array<u32>;
@group(0) @binding(2) var<storage,read> S:array<f32>;
@group(0) @binding(3) var<storage,read_write> x:array<f32>;
override D:u32 = 576u;
fn q8(e:u32)->f32 { let w = W[e>>2u]; return f32((bitcast<i32>(w << (24u - 8u*(e&3u)))) >> 24u); }
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) id:vec3u) {
  let i = id.x; if (i >= D) { return; }
  x[i] = q8(g.tok*D + i) * S[g.tok];
}`,
    rms: `
struct P { residOff:u32, writeResid:u32, eps:f32, n:u32 }
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> w:array<f32>;
@group(0) @binding(3) var<storage,read_write> o:array<f32>;
@group(0) @binding(4) var<storage,read_write> resid:array<f32>;
var<workgroup> red:array<f32,256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_id) lid:vec3u) {
  let t = lid.x; var s = 0.0;
  for (var i = t; i < p.n; i += 256u) { s += x[i]*x[i]; }
  red[t] = s; workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { red[t] += red[t+k]; } workgroupBarrier(); }
  let r = inverseSqrt(red[0] / f32(p.n) + p.eps);
  for (var i = t; i < p.n; i += 256u) {
    o[i] = x[i]*r*w[i];
    if (p.writeResid == 1u) { resid[p.residOff + i] = x[i]; }
  }
}`,
    matvec: `
struct P { rows:u32, cols4:u32, acc:u32, pad:u32 }
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read> W:array<u32>;
@group(0) @binding(2) var<storage,read> S:array<f32>;
@group(0) @binding(3) var<storage,read> x:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
var<workgroup> red:array<f32,${WG}>;
fn unpack(w:u32)->vec4f {
  return vec4f(f32(bitcast<i32>(w<<24u)>>24u), f32(bitcast<i32>(w<<16u)>>24u), f32(bitcast<i32>(w<<8u)>>24u), f32(bitcast<i32>(w)>>24u));
}
@compute @workgroup_size(${WG}) fn main(@builtin(workgroup_id) wid:vec3u, @builtin(local_invocation_id) lid:vec3u) {
  let r = wid.x + wid.y*65535u; if (r >= p.rows) { return; }
  let t = lid.x; let base = r*p.cols4; var s = 0.0;
  for (var c = t; c < p.cols4; c += ${WG}u) { s += dot(unpack(W[base+c]), x[c]); }
  red[t] = s; workgroupBarrier();
  for (var k = ${WG / 2}u; k > 0u; k >>= 1u) { if (t < k) { red[t] += red[t+k]; } workgroupBarrier(); }
  if (t == 0u) { var v = red[0]*S[r]; if (p.acc == 1u) { v += y[r]; } y[r] = v; }
}`,
    rope: `
struct G { pos:u32, tok:u32, steerLayer:u32, steerAlpha:f32 }
struct P { layer:u32, maxSeq:u32, theta:f32, pad:u32 }
@group(0) @binding(0) var<uniform> g:G;
@group(0) @binding(1) var<uniform> p:P;
@group(0) @binding(2) var<storage,read_write> qkv:array<f32>;
@group(0) @binding(3) var<storage,read_write> kc:array<f32>;
@group(0) @binding(4) var<storage,read_write> vc:array<f32>;
const HD = 64u; const NQ = 9u; const NKV = 3u; const D = 576u; const KVD = 192u;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) id:vec3u) {
  let t = id.x; let cb = (p.layer*p.maxSeq + g.pos)*KVD;
  if (t < (NQ+NKV)*32u) {
    let hh = t / 32u; let i = t % 32u; let o = hh*HD;
    let a = f32(g.pos) * pow(p.theta, -2.0*f32(i)/f32(HD));
    let cs = cos(a); let sn = sin(a);
    let x1 = qkv[o+i]; let x2 = qkv[o+i+32u];
    let y1 = x1*cs - x2*sn; let y2 = x2*cs + x1*sn;
    if (hh < NQ) { qkv[o+i] = y1; qkv[o+i+32u] = y2; }
    else { let ko = (hh-NQ)*HD; kc[cb+ko+i] = y1; kc[cb+ko+i+32u] = y2; }
  } else if (t < (NQ+NKV)*32u + KVD) {
    let j = t - (NQ+NKV)*32u; vc[cb+j] = qkv[D+KVD+j];
  }
}`,
    attn: `
struct G { pos:u32, tok:u32, steerLayer:u32, steerAlpha:f32 }
struct P { layer:u32, maxSeq:u32, theta:f32, pad:u32 }
@group(0) @binding(0) var<uniform> g:G;
@group(0) @binding(1) var<uniform> p:P;
@group(0) @binding(2) var<storage,read> qkv:array<f32>;
@group(0) @binding(3) var<storage,read> kc:array<f32>;
@group(0) @binding(4) var<storage,read> vc:array<f32>;
@group(0) @binding(5) var<storage,read_write> probs:array<f32>;
@group(0) @binding(6) var<storage,read_write> o:array<f32>;
const HD = 64u; const NQ = 9u; const KVD = 192u; const LH = 270u;
var<workgroup> red:array<f32,64>;
var<workgroup> q:array<f32,64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid:vec3u, @builtin(local_invocation_id) lid:vec3u) {
  let h = wid.x; let t = lid.x; let kh = h / 3u; let S = g.pos + 1u;
  let col = p.layer*NQ + h;
  q[t] = qkv[h*HD + t]; workgroupBarrier();
  var mx = -1e30;
  for (var s = t; s < S; s += 64u) {
    let ko = (p.layer*p.maxSeq + s)*KVD + kh*HD; var d = 0.0;
    for (var i = 0u; i < HD; i++) { d += q[i]*kc[ko+i]; }
    d *= 0.125; probs[s*LH + col] = d; mx = max(mx, d);
  }
  red[t] = mx; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (t < k) { red[t] = max(red[t], red[t+k]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier();
  var sm = 0.0;
  for (var s = t; s < S; s += 64u) { let e = exp(probs[s*LH + col] - m); probs[s*LH + col] = e; sm += e; }
  red[t] = sm; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (t < k) { red[t] += red[t+k]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  storageBarrier(); workgroupBarrier();
  for (var s = t; s < S; s += 64u) { probs[s*LH + col] *= inv; }
  storageBarrier(); workgroupBarrier();
  var acc = 0.0;
  for (var s = 0u; s < S; s++) { acc += probs[s*LH + col] * vc[(p.layer*p.maxSeq + s)*KVD + kh*HD + t]; }
  o[h*HD + t] = acc;
}`,
    swiglu: `
struct P { layer:u32, maxSeq:u32, theta:f32, pad:u32 }
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read> gu:array<f32>;
@group(0) @binding(2) var<storage,read_write> h:array<f32>;
@group(0) @binding(3) var<storage,read_write> acts:array<f32>;
const I = 1536u;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) id:vec3u) {
  let i = id.x; if (i >= I) { return; }
  let a = gu[i]; let v = a / (1.0 + exp(-a)) * gu[I+i];
  h[i] = v; acts[p.layer*I + i] = v;
}`,
    steer: `
struct G { pos:u32, tok:u32, steerLayer:u32, steerAlpha:f32 }
struct P { layer:u32, maxSeq:u32, theta:f32, pad:u32 }
@group(0) @binding(0) var<uniform> g:G;
@group(0) @binding(1) var<uniform> p:P;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> x:array<f32>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) id:vec3u) {
  let i = id.x; if (i >= 576u || g.steerLayer != p.layer) { return; }
  x[i] += g.steerAlpha * v[i];
}`,
  };

  class GpuModel {
    static async create(man, getBytes, maxSeq = 1024) {
      if (!navigator.gpu) throw new Error('no-webgpu');
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) throw new Error('no-adapter');
      const need = 64 * 1024 * 1024;
      const device = await adapter.requestDevice({
        requiredLimits: { maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024), maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024) }
      });
      const m = new GpuModel(man, device, adapter, maxSeq);
      return m;
    }
    constructor(man, device, adapter, maxSeq) {
      const c = man.config;
      Object.assign(this, { man, device, maxSeq, D: c.hidden_size, I: c.intermediate_size, L: c.num_hidden_layers, H: c.num_attention_heads, KV: c.num_key_value_heads, V: c.vocab_size });
      this.adapterName = (adapter.info && (adapter.info.description || adapter.info.vendor)) || 'WebGPU';
      this.pos = 0; this.lost = false;
      device.lost.then(() => { this.lost = true; });
    }
    buf(size, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
      return this.device.createBuffer({ size: Math.ceil(size / 16) * 16, usage });
    }
    upload(bytes) {
      const b = this.buf(bytes.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      // writeBuffer needs a 4-byte aligned size; tensors here are always multiples of 4.
      this.device.queue.writeBuffer(b, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
      return b;
    }
    // Upload tensors as soon as their bytes have arrived (blob is filled progressively).
    uploadTensors(blob, upTo) {
      this.W = this.W || {};
      for (const [k, t] of Object.entries(this.man.tensors)) {
        if (this.W[k]) continue;
        const end = t.t === 'q8' ? t.soff + t.rows * 4 : t.off + t.n * 4;
        if (end > upTo) continue;
        if (t.t === 'q8') this.W[k] = { rows: t.rows, cols: t.cols, w: this.upload(blob.subarray(t.off, t.off + t.rows * t.cols)), s: this.upload(blob.subarray(t.soff, t.soff + t.rows * 4)) };
        else this.W[k] = { f: this.upload(blob.subarray(t.off, t.off + t.n * 4)) };
      }
    }
    async build() {
      const d = this.device, { D, I, L, H, KV, V, maxSeq } = this, kvd = 192, LH = L * H;
      const pipes = {};
      for (const [k, src] of Object.entries(SRC)) {
        const mod = d.createShaderModule({ code: src });
        const info = await mod.getCompilationInfo();
        const errs = info.messages.filter(x => x.type === 'error');
        if (errs.length) throw new Error('WGSL ' + k + ': ' + errs.map(e => e.lineNum + ':' + e.message).join('; '));
        pipes[k] = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
      }
      const B = this.B = {
        g: this.buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
        x: this.buf(D * 4), xn: this.buf(D * 4), qkv: this.buf((D + 2 * kvd) * 4), ao: this.buf(D * 4),
        gu: this.buf(2 * I * 4), h: this.buf(I * 4), logits: this.buf(V * 4),
        kc: this.buf(L * maxSeq * kvd * 4), vc: this.buf(L * maxSeq * kvd * 4),
        probs: this.buf(maxSeq * LH * 4), acts: this.buf(L * I * 4), resid: this.buf((L + 1) * D * 4),
        steer: this.buf(D * 4),
      };
      this.readSize = V * 4 + L * I * 4 + (L + 1) * D * 4 + maxSeq * LH * 4;
      this.staging = this.buf(this.readSize, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const uni = (arr) => { const b = this.buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST); d.queue.writeBuffer(b, 0, arr); return b; };
      const u32 = (...v) => new Uint32Array(v);
      const mix = (a, b, f, c) => { const ab = new ArrayBuffer(16), dv = new DataView(ab); dv.setUint32(0, a, true); dv.setUint32(4, b, true); dv.setFloat32(8, f, true); dv.setUint32(12, c, true); return new Uint8Array(ab); };
      const bg = (pipe, bufs) => d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
      const ops = [];
      const W = this.W, eps = this.man.config.rms_norm_eps, theta = this.man.config.rope_theta;
      const mv = (Wt, xin, yout, acc) => {
        const rows = Wt.rows, gx = Math.min(rows, 65535), gy = Math.ceil(rows / 65535);
        ops.push([pipes.matvec, bg(pipes.matvec, [uni(u32(rows, Wt.cols / 4, acc ? 1 : 0, 0)), Wt.w, Wt.s, xin, yout]), gx, gy]);
      };
      const rms = (w, residOff, write) => ops.push([pipes.rms, bg(pipes.rms, [uni(mix(residOff, write ? 1 : 0, eps, D)), B.x, w, B.xn, B.resid]), 1, 1]);
      ops.push([pipes.embed, bg(pipes.embed, [B.g, W.embed.w, W.embed.s, B.x]), Math.ceil(D / WG), 1]);
      for (let l = 0; l < L; l++) {
        const lp = uni(mix(l, maxSeq, theta, 0));
        rms(W[l + '.ln1'].f, l * D, true);
        mv(W[l + '.qkv'], B.xn, B.qkv, false);
        ops.push([pipes.rope, bg(pipes.rope, [B.g, lp, B.qkv, B.kc, B.vc]), Math.ceil(((H + KV) * 32 + kvd) / WG), 1]);
        ops.push([pipes.attn, bg(pipes.attn, [B.g, lp, B.qkv, B.kc, B.vc, B.probs, B.ao]), H, 1]);
        mv(W[l + '.o'], B.ao, B.x, true);
        rms(W[l + '.ln2'].f, 0, false);
        mv(W[l + '.gu'], B.xn, B.gu, false);
        ops.push([pipes.swiglu, bg(pipes.swiglu, [lp, B.gu, B.h, B.acts]), Math.ceil(I / WG), 1]);
        mv(W[l + '.down'], B.h, B.x, true);
        ops.push([pipes.steer, bg(pipes.steer, [B.g, lp, B.steer, B.x]), Math.ceil(D / WG), 1]);
      }
      rms(W.norm.f, L * D, true);
      mv(W.embed, B.xn, B.logits, false);
      this.ops = ops;
    }
    reset() { this.pos = 0; }
    rewind(n) { this.pos = n; }
    // steer: optional {layer, vec: Float32Array(D), alpha}
    async step(tok, steer) {
      if (this.lost) throw new Error('gpu-lost');
      const d = this.device, { D, I, L, H, V, pos } = this, LH = L * H, S = pos + 1;
      if (pos >= this.maxSeq) throw new Error('context full');
      const gb = new ArrayBuffer(16), dv = new DataView(gb);
      dv.setUint32(0, pos, true); dv.setUint32(4, tok, true);
      dv.setUint32(8, steer ? steer.layer : 0xffffffff, true); dv.setFloat32(12, steer ? steer.alpha : 0, true);
      d.queue.writeBuffer(this.B.g, 0, gb);
      if (steer && steer.vec !== this._sv) { d.queue.writeBuffer(this.B.steer, 0, steer.vec); this._sv = steer.vec; }
      const enc = d.createCommandEncoder(), pass = enc.beginComputePass();
      for (const [p, b, x, y] of this.ops) { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(x, y); }
      pass.end();
      const oL = 0, oA = V * 4, oR = oA + L * I * 4, oP = oR + (L + 1) * D * 4, pb = S * LH * 4;
      enc.copyBufferToBuffer(this.B.logits, 0, this.staging, oL, V * 4);
      enc.copyBufferToBuffer(this.B.acts, 0, this.staging, oA, L * I * 4);
      enc.copyBufferToBuffer(this.B.resid, 0, this.staging, oR, (L + 1) * D * 4);
      enc.copyBufferToBuffer(this.B.probs, 0, this.staging, oP, Math.ceil(pb / 4) * 4);
      d.queue.submit([enc.finish()]);
      await this.staging.mapAsync(GPUMapMode.READ, 0, oP + Math.ceil(pb / 16) * 16);
      const src = this.staging.getMappedRange(0, oP + Math.ceil(pb / 16) * 16);
      const res = {
        logits: new Float32Array(src.slice(oL, oL + V * 4)),
        acts: new Float32Array(src.slice(oA, oA + L * I * 4)),
        resid: new Float32Array(src.slice(oR, oR + (L + 1) * D * 4)),
        attn: new Float32Array(src.slice(oP, oP + pb)),
        pos,
      };
      this.staging.unmap();
      this.pos++;
      return res;
    }
  }
  root.GpuModel = GpuModel;
})(self);
