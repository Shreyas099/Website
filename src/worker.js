// Worker for shreyasr.dev. Static files are served by the assets layer; this
// script only handles POST /api/contact and hands everything else back to it.
//
// Bindings (configured in wrangler.jsonc; the secret values live only in Cloudflare):
//   ASSETS              static assets
//   EMAIL               send_email, restricted to the CONTACT_FROM sender
//   CONTACT_LIMIT       ratelimit, per visitor IP
//   CONTACT_FROM        plain text, sender address on shreyasr.dev
//   TURNSTILE_HOSTNAMES plain text, comma-separated allowed hostnames
//   CONTACT_TO          secret, the inbox that receives messages
//   TURNSTILE_SECRET    secret, Turnstile widget secret key

const MAX_BODY = 32 * 1024;
const LIMITS = { name: 100, email: 254, message: 5000 };
const EMAIL_RE = /^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$/;

const json = (status, body, headers = {}) =>
  Response.json(body, { status, headers: { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", ...headers } });

const oneLine = (v) => v.replace(/[\p{Cc}\p{Cf}\u2028\u2029]+/gu, " ").replace(/\s+/g, " ").trim();
const multiLine = (v) => v.replace(/\r\n?/g, "\n").replace(/[^\P{Cc}\n\t]/gu, "").trim();

// Reads at most MAX_BODY bytes, whatever Content-Length claims.
async function readBody(request) {
  if (!request.body) return "";
  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let size = 0, text = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return text + decoder.decode();
    size += value.byteLength;
    if (size > MAX_BODY) { await reader.cancel(); return null; }
    text += decoder.decode(value, { stream: true });
  }
}

function validate(data) {
  const str = (k) => (typeof data[k] === "string" ? data[k] : "");
  const name = oneLine(str("name")), email = str("email").trim(), message = multiLine(str("message"));
  const fields = {};
  if (!name) fields.name = "Add your name.";
  else if (name.length > LIMITS.name) fields.name = `Keep your name under ${LIMITS.name} characters.`;
  if (!email) fields.email = "Add your email so I can reply.";
  else if (email.length > LIMITS.email || !EMAIL_RE.test(email)) fields.email = "That email address doesn't look right.";
  if (!message) fields.message = "Write a message first.";
  else if (message.length > LIMITS.message) fields.message = `Keep the message under ${LIMITS.message} characters.`;
  return { name, email, message, fields };
}

async function passesTurnstile(token, ip, env) {
  const hostnames = new Set((env.TURNSTILE_HOSTNAMES ?? "").split(",").map((h) => h.trim()).filter(Boolean));
  if (typeof token !== "string" || !token || token.length > 2048 || !hostnames.size) return false;
  try {
    const body = new URLSearchParams({ secret: env.TURNSTILE_SECRET, response: token });
    if (ip) body.set("remoteip", ip);
    const r = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
      method: "POST", body, signal: AbortSignal.timeout(10_000),
    });
    if (!r.ok) throw new Error(`siteverify ${r.status}`);
    const result = await r.json();
    if (!result.success) console.warn("turnstile rejected", result["error-codes"]);
    return result.success === true && result.action === "contact" && hostnames.has(result.hostname);
  } catch (err) {
    console.error("turnstile check failed", err instanceof Error ? err.message : String(err));
    return false;
  }
}

async function contact(request, env) {
  if (request.method !== "POST") return json(405, { ok: false, error: "method" }, { Allow: "POST" });
  if (request.headers.get("Origin") !== new URL(request.url).origin) return json(403, { ok: false, error: "origin" });
  if (!/^application\/json\b/i.test(request.headers.get("Content-Type") ?? "")) return json(415, { ok: false, error: "type" });

  const ip = request.headers.get("CF-Connecting-IP") ?? "";
  const { success } = await env.CONTACT_LIMIT.limit({ key: `contact:${ip}` });
  if (!success) return json(429, { ok: false, error: "rate" }, { "Retry-After": "60" });

  const raw = await readBody(request);
  if (raw === null) return json(413, { ok: false, error: "size" });
  let data;
  try { data = JSON.parse(raw); } catch { return json(400, { ok: false, error: "json" }); }
  if (!data || typeof data !== "object") return json(400, { ok: false, error: "json" });

  const { name, email, message, fields } = validate(data);
  if (Object.keys(fields).length) return json(422, { ok: false, error: "fields", fields });
  if (!(await passesTurnstile(data.token, ip, env))) return json(403, { ok: false, error: "turnstile" });

  try {
    await env.EMAIL.send({
      from: { email: env.CONTACT_FROM, name: "shreyasr.dev contact form" },
      to: env.CONTACT_TO,
      replyTo: email,
      subject: `Message from ${name} via shreyasr.dev`,
      text: `${message}\n\n--\nFrom: ${name} <${email}>\nSent with the contact form on shreyasr.dev. Reply to this email to answer them.\n`,
    });
  } catch (err) {
    // The error code is enough to debug; visitor details stay out of the logs.
    console.error("contact email failed", err?.code ?? err?.name ?? "unknown");
    return json(502, { ok: false, error: "send" });
  }
  return json(200, { ok: true });
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    if (pathname === "/api/contact") return contact(request, env);
    return env.ASSETS.fetch(request); // serves the 404 page for unknown paths
  },
};
