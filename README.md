# shreyasr.dev

The code of my portfolio, [shreyasr.dev](https://shreyasr.dev): a site you fly through like a forward pass, and a [lab](https://shreyasr.dev/lab/) where a small language model runs in your browser with its internals drawn live.

- `public/`: the site, plain HTML, CSS and JavaScript with no build step. Everything in this folder is public.
  - `index.html`: the main page. The text lives in the `DATA` object at the top of its module script.
  - `lab/`: the lab, with hand-written WebGPU kernels, a CPU fallback and the model weights.
  - `_headers`: security and caching headers.
- `src/worker.js`: the Cloudflare Worker behind the contact form.
- `wrangler.jsonc`: the Cloudflare settings.

## Run it

Needs Node.js 22.19 or newer.

```sh
npm install
npm run dev
```

The contact form needs two secrets, `CONTACT_TO` and `TURNSTILE_SECRET`. They are stored in Cloudflare and are not in this repository.

## Change it

Every push to `main` goes live on shreyasr.dev through Cloudflare Workers Builds. To undo a change, revert its commit and push.

Browsers keep `public/vendor/` and `public/lab/w/*.wasm` for 30 days. If one of those files changes, give it a new name and update the links to it.

## Credits

[Three.js](https://threejs.org), [GSAP](https://gsap.com) and [Lenis](https://lenis.dev). The lab runs [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) by Hugging Face (Apache 2.0), with weights quantized to int8.
