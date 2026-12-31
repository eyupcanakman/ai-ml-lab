// The ESP32 firmware (esp32/fw/firmware/main/main.c) ported to JavaScript, step for step:
// int8 weights with one scale per row, a 128-position ring of keys and values, product-key routing
// (top 32 subkeys per half, then the best 64 of the 32 x 32 grid). With one-request routing (route_from >= 0,
// the Goal 1 model) every fetch layer routes from the plain-normalized state entering block route_from, and a
// single call fetchAll([{layer, ids}, ...]) brings all their rows in one round trip; each layer's experts then
// act on that layer's own input. Rows are 4-bit (dim/2 packed bytes + fp16 scale, up then down) or 8-bit.

const W = 128, PKSUB = 256, PKDIM = 32, TOPK = 32;  // width, heads and kv heads come from the device file's cfg

export function parseBlocks(buf) {
  const dv = new DataView(buf), u8 = new Uint8Array(buf);
  if (String.fromCharCode(...u8.slice(0, 4)) !== "ESPM") throw new Error("device.bin: bad magic");
  const n = dv.getUint32(4, true), tab = {};
  for (let i = 0; i < n; i++) {
    const o = 8 + 32 * i;
    let name = "";
    for (let j = 0; j < 24 && u8[o + j]; j++) name += String.fromCharCode(u8[o + j]);
    tab[name] = { off: dv.getUint32(o + 24, true), bytes: dv.getUint32(o + 28, true) };
  }
  return tab;
}

function h2f(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

export class Device {
  constructor(buf) {
    this.buf = buf;
    this.tab = parseBlocks(buf);
    const cfg = this.i32("cfg");
    [this.dim, this.L, this.NH, this.NKV, this.V, this.HID, , , , this.FK, this.fmask] = cfg;
    this.D = this.dim; this.HD = this.D / this.NH;
    const { D } = this;
    this.RF = cfg.length > 11 ? cfg[11] : -2;
    this.R4 = cfg.length > 13 && cfg[13] === 4;
    this.REC = this.R4 ? D + 4 : 2 * D + 4;  // bytes per expert record: 68 (4-bit) or 132 (8-bit)
    this.BF = cfg.length > 12 && cfg[12] === 1;  // the board keeps this model's attention cache in bfloat16
    this.emb = this.q8("emb", D);
    this.norm = this.f32("norm");
    this.ly = [];
    for (let l = 0; l < this.L; l++) {
      const y = { wq: this.q8(`l${l}.wq`, D), wk: this.q8(`l${l}.wk`, D), wv: this.q8(`l${l}.wv`, D),
        wo: this.q8(`l${l}.wo`, D), an: this.f32(`l${l}.an`), fn: this.f32(`l${l}.fn`) };
      if (this.isFetch(l)) {
        y.query = this.q8(`l${l}.query`, D);
        y.keys = this.f32(`l${l}.keys`);
        y.temp = this.f32(`l${l}.temp`)[0];
      } else {
        y.w1 = this.q8(`l${l}.w1`, D); y.w3 = this.q8(`l${l}.w3`, D); y.w2 = this.q8(`l${l}.w2`, this.HID);
      }
      this.ly.push(y);
    }
    this.fetchLayers = [...Array(this.L).keys()].filter((l) => this.isFetch(l));
    this.initVocab();
    this.reset();
  }
  isFetch(l) { return (this.fmask >> l) & 1; }
  blk(n) { const t = this.tab[n]; if (!t) throw new Error("missing block " + n); return t; }
  f32(n) { const t = this.blk(n); return new Float32Array(this.buf, t.off, t.bytes / 4); }
  i32(n) { const t = this.blk(n); return new Int32Array(this.buf, t.off, t.bytes / 4); }
  q8(n, cols) {
    const t = this.blk(n + ".q");
    return { q: new Int8Array(this.buf, t.off, t.bytes), s: this.f32(n + ".s"), rows: t.bytes / cols, cols };
  }
  // bytes the chip keeps in flash (everything in device.bin except the tokenizer table)
  deviceBytes() { return Object.entries(this.tab).filter(([n]) => n !== "vocab").reduce((a, [, t]) => a + t.bytes, 0); }

  reset() {
    const { NKV, HD } = this;
    this.kc = this.ly.map(() => new Float32Array(W * NKV * HD));
    this.vc = this.ly.map(() => new Float32Array(W * NKV * HD));
  }

  static matvec(m, x, y) {
    const { q, s, rows, cols } = m;
    for (let r = 0, o = 0; r < rows; r++, o += cols) {
      let acc = 0;
      for (let j = 0; j < cols; j++) acc += q[o + j] * x[j];
      y[r] = acc * s[r];
    }
  }
  static rmsnorm(x, w, o) {
    const D = x.length;
    let ss = 0;
    for (let i = 0; i < D; i++) ss += x[i] * x[i];
    const r = 1 / Math.sqrt(ss / D + 1e-5);
    for (let i = 0; i < D; i++) o[i] = x[i] * r * w[i];
  }
  // insert (v, i) into a descending list of cap entries; ties keep the earlier index first
  static topins(vals, idx, cnt, cap, v, i) {
    if (cnt === cap && !(v > vals[cap - 1])) return cnt;
    let p = cnt < cap ? cnt : cap - 1;
    while (p > 0 && vals[p - 1] < v) { vals[p] = vals[p - 1]; idx[p] = idx[p - 1]; p--; }
    vals[p] = v; idx[p] = i;
    return cnt < cap ? cnt + 1 : cnt;
  }

  route(l, x) {
    const y = this.ly[l], q = new Float32Array(2 * PKDIM), FK = this.FK;
    Device.matvec(y.query, x, q);
    const v = [new Float64Array(TOPK), new Float64Array(TOPK)], ix = [new Int32Array(TOPK), new Int32Array(TOPK)];
    for (let h = 0; h < 2; h++) {
      let n = 0;
      for (let d = 0; d < PKDIM; d++) n += q[h * PKDIM + d] ** 2;
      const f = y.temp / Math.max(Math.sqrt(n), 1e-12);
      let cnt = 0;
      for (let k = 0; k < PKSUB; k++) {
        const o = (h * PKSUB + k) * PKDIM;
        let s = 0;
        for (let d = 0; d < PKDIM; d++) s += q[h * PKDIM + d] * f * y.keys[o + d];
        cnt = Device.topins(v[h], ix[h], cnt, TOPK, s, k);
      }
    }
    const sc = new Float64Array(FK), gi = new Int32Array(FK);
    let cnt = 0;
    for (let a = 0; a < TOPK; a++)
      for (let b = 0; b < TOPK; b++) cnt = Device.topins(sc, gi, cnt, FK, v[0][a] + v[1][b], a * TOPK + b);
    const ids = new Uint32Array(FK);
    for (let k = 0; k < FK; k++) ids[k] = ix[0][(gi[k] / TOPK) | 0] * PKSUB + ix[1][gi[k] % TOPK];
    return { sc, ids };
  }

  expertFFN(rows, sc, x, out) {
    const { D } = this;
    const dv = new DataView(rows.buffer, rows.byteOffset, rows.byteLength), K = sc.length, REC = this.REC;
    const i8 = new Int8Array(rows.buffer, rows.byteOffset, rows.byteLength);
    let mx = sc[0], sum = 0;
    const g = new Float64Array(K);
    for (let k = 0; k < K; k++) { g[k] = Math.exp(sc[k] - mx); sum += g[k]; }
    out.fill(0);
    if (this.R4) {  // two 4-bit values per byte, low nibble first, two's complement (-7..7)
      const hb = D / 2, u8 = new Uint8Array(rows.buffer, rows.byteOffset, rows.byteLength);
      for (let k = 0; k < K; k++) {
        const o = k * REC;
        let hs = 0;
        for (let d = 0; d < hb; d++) { const b = u8[o + d]; hs += (((b << 28) >> 28)) * x[2 * d] + ((b << 24) >> 28) * x[2 * d + 1]; }
        const h = hs * h2f(dv.getUint16(o + hb, true));
        const a = 0.5 * h * (1 + erf(h * Math.SQRT1_2)) * (g[k] / sum) * h2f(dv.getUint16(o + D + 2, true));
        for (let d = 0; d < hb; d++) { const b = u8[o + hb + 2 + d]; out[2 * d] += a * ((b << 28) >> 28); out[2 * d + 1] += a * ((b << 24) >> 28); }
      }
      return;
    }
    for (let k = 0; k < K; k++) {
      const o = k * REC;
      let hs = 0;
      for (let d = 0; d < D; d++) hs += i8[o + d] * x[d];
      const h = hs * h2f(dv.getUint16(o + 64, true));
      const a = 0.5 * h * (1 + erf(h * Math.SQRT1_2)) * (g[k] / sum) * h2f(dv.getUint16(o + 130, true));
      for (let d = 0; d < D; d++) out[d] += a * i8[o + D + 2 + d];
    }
  }

  // one token: returns the logits. fetchRows(layer, ids) is one round trip for one layer; fetchAll(list) one
  // round trip for every fetch layer at once (one-request routing). onFetch(layer, ids, rows) is told about every
  // layer's rows, onLayer(layer) when each layer starts.
  async step(tok, pos, fetchRows, onFetch, onLayer, fetchAll) {
    const { D, NH, NKV, HD } = this;
    const x = new Float32Array(D), h = new Float32Array(D), q = new Float32Array(D), k = new Float32Array(NKV * HD),
      vv = new Float32Array(NKV * HD), o = new Float32Array(D), t = new Float32Array(D),
      a = new Float32Array(this.HID), b = new Float32Array(this.HID), att = new Float64Array(W);
    for (let d = 0; d < D; d++) x[d] = this.emb.q[tok * D + d] * this.emb.s[tok];
    const n = Math.min(pos + 1, W);
    const pre = new Map();  // one-request routing: layer -> { sc, ids, rows }
    for (let l = 0; l < this.L; l++) {
      const y = this.ly[l];
      if (onLayer) await onLayer(l);
      if (l === this.RF && this.fetchLayers.length) {
        let ss = 0;
        for (let d = 0; d < D; d++) ss += x[d] * x[d];
        const r = 1 / Math.sqrt(ss / D + 1e-5), shared = new Float32Array(D);
        for (let d = 0; d < D; d++) shared[d] = x[d] * r;
        const list = this.fetchLayers.map((fl) => ({ layer: fl, ...this.route(fl, shared) }));
        const rows = fetchAll ? await fetchAll(list) : await Promise.all(list.map((e) => fetchRows(e.layer, e.ids)));
        list.forEach((e, i) => { pre.set(e.layer, { ...e, rows: rows[i] }); if (onFetch) onFetch(e.layer, e.ids, rows[i]); });
      }
      Device.rmsnorm(x, y.an, h);
      Device.matvec(y.wq, h, q); Device.matvec(y.wk, h, k); Device.matvec(y.wv, h, vv);
      for (let hh = 0; hh < NH + NKV; hh++) {
        const z = hh < NH ? q : k, base = hh < NH ? hh * HD : (hh - NH) * HD;
        for (let p = 0; p < HD / 2; p++) {
          const an = pos / 10000 ** ((2 * p) / HD), c = Math.cos(an), s = Math.sin(an);
          const e = z[base + 2 * p], od = z[base + 2 * p + 1];
          z[base + 2 * p] = e * c - od * s;
          z[base + 2 * p + 1] = e * s + od * c;
        }
      }
      if (this.BF) { bf16round(k); bf16round(vv); }
      this.kc[l].set(k, (pos % W) * NKV * HD);
      this.vc[l].set(vv, (pos % W) * NKV * HD);
      for (let hh = 0; hh < NH; hh++) {
        const kv = (hh / (NH / NKV)) | 0;
        let mx = -1e30, sum = 0;
        for (let j = 0; j < n; j++) {
          const kr = ((pos - j) % W) * NKV * HD + kv * HD;
          let s = 0;
          for (let d = 0; d < HD; d++) s += this.kc[l][kr + d] * q[hh * HD + d];
          att[j] = s / Math.sqrt(HD);
          if (att[j] > mx) mx = att[j];
        }
        for (let j = 0; j < n; j++) { att[j] = Math.exp(att[j] - mx); sum += att[j]; }
        for (let d = 0; d < HD; d++) {
          let acc = 0;
          for (let j = 0; j < n; j++) acc += att[j] * this.vc[l][((pos - j) % W) * NKV * HD + kv * HD + d];
          o[hh * HD + d] = acc / sum;
        }
      }
      Device.matvec(y.wo, o, t);
      for (let d = 0; d < D; d++) x[d] += t[d];
      Device.rmsnorm(x, y.fn, h);
      if (this.isFetch(l) && pre.has(l)) {
        const e = pre.get(l);
        this.expertFFN(e.rows, e.sc, h, t);  // rows fetched at block RF, applied to this layer's own input
      } else if (this.isFetch(l)) {
        const { sc, ids } = this.route(l, h);
        const rows = await fetchRows(l, ids);  // the one network round trip of this layer
        if (onFetch) onFetch(l, ids, rows);
        this.expertFFN(rows, sc, h, t);
      } else {
        Device.matvec(y.w1, h, a); Device.matvec(y.w3, h, b);
        for (let j = 0; j < this.HID; j++) a[j] = (a[j] / (1 + Math.exp(-a[j]))) * b[j];
        Device.matvec(y.w2, a, t);
      }
      for (let d = 0; d < D; d++) x[d] += t[d];
    }
    Device.rmsnorm(x, this.norm, h);
    const lg = new Float32Array(this.V);
    Device.matvec(this.emb, h, lg);
    return lg;
  }

  // ---- tokenizer (llama2.c tokenizer.bin: max_len, then per token: f32 score, i32 len, bytes) ----
  initVocab() {
    const t = this.blk("vocab"), dv = new DataView(this.buf, t.off, t.bytes), td = new TextDecoder();
    this.pieces = []; this.scores = []; this.lookup = new Map();
    let p = 4;
    for (let i = 0; i < this.V; i++) {
      const sc = dv.getFloat32(p, true), len = dv.getInt32(p + 4, true);
      const s = td.decode(new Uint8Array(this.buf, t.off + p + 8, len));
      this.pieces.push(s); this.scores.push(sc);
      if (!this.lookup.has(s)) this.lookup.set(s, i);
      p += 8 + len;
    }
  }
  encode(text) {
    const t = [1];
    if (text.length) t.push(this.lookup.get(" "));
    for (const ch of text) {
      const id = this.lookup.get(ch);
      if (id !== undefined) t.push(id);
      else for (const b of new TextEncoder().encode(ch)) t.push(b + 3);
    }
    for (;;) {
      let best = -1e10, bi = -1, bid = -1;
      for (let i = 1; i < t.length - 1; i++) {
        const id = this.lookup.get(this.pieces[t[i]] + this.pieces[t[i + 1]]);
        if (id !== undefined && this.scores[id] > best) { best = this.scores[id]; bi = i; bid = id; }
      }
      if (bi < 0) break;
      t.splice(bi, 2, bid);
    }
    return t;
  }
  piece(prev, tok) {
    let s = this.pieces[tok];
    if (prev === 1 && s.startsWith(" ")) s = s.slice(1);
    const m = /^<0x([0-9A-F]{2})>$/.exec(s);
    if (m) { const c = parseInt(m[1], 16); return c === 10 ? "\n" : c < 128 ? String.fromCharCode(c) : ""; }
    return s;
  }
}

export function sample(lg, temp, rng = Math.random) {
  let best = 0;
  for (let j = 1; j < lg.length; j++) if (lg[j] > lg[best]) best = j;
  if (temp <= 0) return best;
  let sum = 0;
  const p = new Float64Array(lg.length);
  for (let j = 0; j < lg.length; j++) { p[j] = Math.exp((lg[j] - lg[best]) / temp); sum += p[j]; }
  let r = rng() * sum;
  for (let j = 0; j < lg.length; j++) { r -= p[j]; if (r <= 0) return j; }
  return best;
}

// round a Float32Array to bfloat16 in place (nearest, ties to even), as f2bf in the firmware does
function bf16round(a) {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
  for (let i = 0; i < u.length; i++) u[i] = (u[i] + 0x7fff + ((u[i] >>> 16) & 1)) & 0xffff0000;
}

// erf with max error 1.2e-7 (Numerical Recipes erfc), enough for float32 parity with erff
function erf(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}

// a small seeded generator, so two models can be given the same random draws
export function seeded(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
