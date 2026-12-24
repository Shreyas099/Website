// Runs the CPU engine off the main thread so the page stays smooth on machines without WebGPU.
importScripts('engine-cpu.js');
let model = null;
self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      model = new CpuModel(m.man, new Uint8Array(m.blob), m.maxSeq);
      self.postMessage({ type: 'ready' });
    } else if (m.type === 'step') {
      const r = model.step(m.tok, m.steer ? [m.steer] : null);
      self.postMessage({ type: 'result', id: m.id, r }, [r.logits.buffer, r.attn.buffer, r.acts.buffer, r.resid.buffer]);
    } else if (m.type === 'rewind') {
      model.pos = m.n;
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) });
  }
};
self.postMessage({ type: 'hello' });
