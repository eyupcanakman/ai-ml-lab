import { Device, sample, seeded } from "./model.js";

const $ = (id) => document.getElementById(id);
// the status line is one line long; its full text also goes in the tooltip
new MutationObserver(() => { const st = $("status"); if (st.title !== st.textContent) st.title = st.textContent; })
  .observe(document.getElementById("status") || document.body, { childList: true, characterData: true, subtree: true });
const NS = "http://www.w3.org/2000/svg";
const MAX_POS = 160;  // pieces per story (the chip's ring keeps the last 128)
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
// every wait ends at once when Stop is pressed, so stopping never waits out an animation or a pause
const wakers = new Set();
const sleep = (ms) => new Promise((r) => {
  if (stopReq) return r();  // after Stop, the rest of the current token runs without waiting
  const done = () => { clearTimeout(t); wakers.delete(done); r(); };
  const t = setTimeout(done, ms);
  wakers.add(done);
});
const wakeAll = () => { for (const w of [...wakers]) w(); };
// timing of the real board (ESP32-WROOM-32, 240 MHz, one compute core) on a home network, measured 2026-12-27
// with this model: 30.7 ms of chip work per token; the four requests of a token leave while the chip still routes
// the other layers and runs block 1's attention, which hides about 12 ms of the reply (see the page text)
const CHIP_MS = 30.7, HIDE_MS = 12;
// the dense rival: 557K numbers, all on the chip; 15.75 tok/s measured on the same board and firmware (int8, window 128)
const DENSE_MS = 1000 / 15.75;
let pace = 1;  // wall time per board millisecond of the expert model (slow motion and timer overhead), shared with the rival
let paceSet = null;  // resolves once the expert model has timed its first written token, so the rival starts in step
const lag = () => Number($("lag").value);  // the average reply time: request out to the last row in
// Real replies vary. Each one is drawn from a lognormal with the chosen average; a spread of 0.35 makes the
// simulated night speed equal the board's measured 29.05 tok/s at a 15 ms average (p90 about 1.6 x the median).
const JITTER = 0.35;
function replyMs() {
  const u = 1 - Math.random(), v = Math.random();
  const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  return lag() * Math.exp(JITTER * z - JITTER * JITTER / 2);
}
function phi(x) {  // standard normal CDF (Abramowitz and Stegun 7.1.26)
  const t = 1 / (1 + 0.3275911 * Math.abs(x) / Math.SQRT2);
  const e = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x / 2);
  return x >= 0 ? (1 + e) / 2 : (1 - e) / 2;
}
function meanWait() {  // average of max(0, reply - HIDE_MS) over the lognormal replies
  const m = lag(), k = HIDE_MS, s = JITTER, d1 = (Math.log(m / k) + s * s / 2) / s;
  return m * phi(d1) - k * phi(d1 - s);
}
let tokMs = 0, waitMs = 0;  // waitMs: the part of the token spent idle, waiting for rows  // board time of the current token: chip work + the part of the reply not hidden behind it
async function chipWork(ms) {  // the chip's own computing, timed at the board's measured speed
  await sleep(ms);
  tokMs += ms;  // counted at the board's time: browser timers run a little long, which is not the chip's cost
}
function showEstimate() {
  if (!dev) return;
  const chip = CHIP_MS, wait = meanWait(), total = chip + wait;
  $("estLine").textContent = `Per token, ${chip} ms chip work + ${wait.toFixed(1)} ms waiting on average (replies average ${lag()} ms ` +
    `and vary, ${HIDE_MS} ms of each hidden behind the chip's work) = ${total.toFixed(1)} ms, so about ${(1000 / total).toFixed(1)} tokens per second.`;
}

function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

// ---------- the real path: chip -> WiFi radio -> home router -> cable -> row server ----------
// geometry (viewBox 1000 x 380)
const ANT = { x: 250, y: 78 };                       // end of the module's antenna
const RT = { x: 430, y: 104, w: 120, h: 48 };        // router
const SV = { x: 640, y: 36, w: 340, h: 332 };        // server
const BANK = { x: 676, w: 284, h: 44, y0: 92, dy: 66 };
const svg = $("link");
const chipRows = new Map();   // layer -> row rect on the chip
const lanes = new Map();      // fetch layer -> bank drawing
let radio, cable, packet, linkMsg;

function drawRig(dev) {
  // dev board and module
  el("rect", { x: 20, y: 30, width: 270, height: 338, rx: 10, fill: "#0b3326", stroke: "#1d4a39", "stroke-width": 2 }, svg);
  for (let i = 0; i < 17; i++) {
    el("circle", { cx: 36, cy: 54 + i * 18.5, r: 4.3, fill: "none", stroke: "#d6ae52", "stroke-width": 2 }, svg);
    el("circle", { cx: 274, cy: 54 + i * 18.5, r: 4.3, fill: "none", stroke: "#d6ae52", "stroke-width": 2 }, svg);
  }
  el("rect", { x: 56, y: 48, width: 198, height: 300, rx: 4, fill: "#0a2c20", stroke: "#1d4a39" }, svg);
  el("path", { d: "M70 70 h22 v16 h15 v-16 h15 v16 h15 v-16 h15 v16 h15 v-16 h15 v16 h15 v-16 h22 v8 h16",
    fill: "none", stroke: "#d6ae52", "stroke-width": 2.2 }, svg);
  el("rect", { x: 68, y: 100, width: 174, height: 236, rx: 3, fill: "#b9bdb5" }, svg);
  el("text", { x: 155, y: 124, "text-anchor": "middle", class: "silk", style: "fill:#2a2f2a" }, svg, "ESP32-WROOM-32");
  el("text", { x: 155, y: 141, "text-anchor": "middle", class: "small", style: "fill:#4a524a" }, svg, "189K numbers, 128 pieces");
  // the model's five layers, run in order on the chip
  for (let l = 0; l < dev.L; l++) {
    const y = 154 + l * 35, f = dev.isFetch(l);
    const r = el("rect", { x: 80, y, width: 150, height: 28, rx: 3, class: "lrow" }, svg);
    el("text", { x: 90, y: y + 18.5, class: "lname" }, svg, `Layer ${l + 1}`);
    el("text", { x: 220, y: y + 18.5, class: "lkind", "text-anchor": "end" }, svg, f ? "server experts" : "on the chip");
    chipRows.set(l, r);
  }

  // radio between the antenna and the router, drawn as a dashed hop with wave arcs
  radio = el("path", { d: `M${ANT.x + 14} ${ANT.y} L${RT.x + 22} ${ANT.y}`, class: "radio" }, svg);
  for (let i = 1; i <= 3; i++) {
    el("path", { d: arc(RT.x + 22, ANT.y, 7 + i * 7, 130, 230), class: "wave" }, svg);
  }
  el("text", { x: (ANT.x + RT.x) / 2 + 18, y: ANT.y - 22, "text-anchor": "middle", class: "small" }, svg, "Home WiFi");

  // router
  el("line", { x1: RT.x + 22, y1: ANT.y, x2: RT.x + 22, y2: RT.y, class: "rant" }, svg);
  el("line", { x1: RT.x + RT.w - 22, y1: ANT.y, x2: RT.x + RT.w - 22, y2: RT.y, class: "rant" }, svg);
  el("rect", { x: RT.x, y: RT.y, width: RT.w, height: RT.h, rx: 6, class: "box" }, svg);
  for (let i = 0; i < 4; i++) el("circle", { cx: RT.x + 30 + i * 20, cy: RT.y + 32, r: 3, class: "led" }, svg);
  el("text", { x: RT.x + RT.w / 2, y: RT.y + 20, "text-anchor": "middle", class: "small" }, svg, "Router");

  // cable from the router to the server
  cable = el("path", { d: `M${RT.x + RT.w} ${RT.y + RT.h / 2} H${SV.x}`, class: "cable" }, svg);
  el("text", { x: (RT.x + RT.w + SV.x) / 2, y: RT.y + RT.h / 2 - 10, "text-anchor": "middle", class: "small" }, svg, "Cable");

  // row server with one bank file per fetch layer
  el("rect", { x: SV.x, y: SV.y, width: SV.w, height: SV.h, rx: 8, class: "box" }, svg);
  el("text", { x: SV.x + 18, y: SV.y + 28, class: "silk" }, svg, "Row server");
  el("text", { x: SV.x + SV.w - 18, y: SV.y + 28, class: "small", "text-anchor": "end" }, svg, "looks rows up, no math");
  const entryY = RT.y + RT.h / 2;
  dev.fetchLayers.forEach((layer, k) => {
    const y = BANK.y0 + k * BANK.dy, cy = y + BANK.h / 2;
    const bus = el("path", { d: `M${SV.x} ${entryY} H${SV.x + 16} V${cy} H${BANK.x}`, class: "bus" }, svg);
    const bank = el("rect", { x: BANK.x, y, width: BANK.w, height: BANK.h, rx: 3, class: "bank" }, svg);
    el("text", { x: BANK.x, y: y - 5, class: "small" }, svg, `Layer ${layer + 1} experts, 65,536`);
    const rtt = el("text", { x: BANK.x + BANK.w, y: y - 5, class: "rtt", "text-anchor": "end" }, svg, "");
    const ticks = el("g", {}, svg);
    lanes.set(layer, { y, bus, bank, ticks, rtt, path: null });
  });

  // one invisible path per fetch layer for the packet: antenna -> router -> cable -> bus -> bank
  for (const [layer, ln] of lanes) {
    const cy = ln.y + BANK.h / 2;
    ln.path = el("path", { d: `M${ANT.x + 14} ${ANT.y} H${RT.x + 22} V${entryY} H${SV.x + 16} V${cy} H${BANK.x}`,
      fill: "none", stroke: "none" }, svg);
    ln.len = ln.path.getTotalLength();
  }
  packet = el("circle", { r: 6, class: "packet", visibility: "hidden" }, svg);
  linkMsg = $("linkMsg");
}

function arc(cx, cy, r, a0, a1) {
  const p = (a) => [cx + r * Math.cos((a * Math.PI) / 180), cy + r * Math.sin((a * Math.PI) / 180)];
  const [x0, y0] = p(a0), [x1, y1] = p(a1);
  return `M${x0} ${y0} A${r} ${r} 0 0 1 ${x1} ${y1}`;
}

function setLayer(l) {
  for (const [k, r] of chipRows) r.classList.toggle("on", k === l);
}
function lightPath(layer, on) {
  const ln = lanes.get(layer);
  for (const e of [radio, cable, ln.bus, ln.bank]) e.classList.toggle("on", on);
}
// move the packet along a layer's path, forward (request) or back (rows); resolves when it arrives
function travel(layer, back, ms, big) {
  const ln = lanes.get(layer);
  packet.setAttribute("r", big ? 8 : 5);
  packet.classList.toggle("rows", big);
  packet.setAttribute("visibility", "visible");
  return new Promise((done) => {
    const t0 = performance.now();
    const frame = (now) => {
      const f = stopReq ? 1 : Math.min(1, (now - t0) / ms), e = f < .5 ? 2 * f * f : 1 - 2 * (1 - f) ** 2;
      const p = ln.path.getPointAtLength((back ? 1 - e : e) * ln.len);
      packet.setAttribute("cx", p.x); packet.setAttribute("cy", p.y);
      if (f < 1) requestAnimationFrame(frame); else { packet.setAttribute("visibility", "hidden"); done(); }
    };
    requestAnimationFrame(frame);
  });
}
// the same, for several lanes at once: one packet per layer, all moving together
function travelAll(layers, back, ms, big) {
  const dots = layers.map(() => { const c = el("circle", { r: big ? 8 : 5, class: "packet" + (big ? " rows" : "") }, svg); return c; });
  return new Promise((done) => {
    const t0 = performance.now();
    const frame = (now) => {
      const f = stopReq ? 1 : Math.min(1, (now - t0) / ms), e = f < .5 ? 2 * f * f : 1 - 2 * (1 - f) ** 2;
      layers.forEach((l, i) => {
        const ln = lanes.get(l), p = ln.path.getPointAtLength((back ? 1 - e : e) * ln.len);
        dots[i].setAttribute("cx", p.x); dots[i].setAttribute("cy", p.y);
      });
      if (f < 1) requestAnimationFrame(frame); else { dots.forEach((d) => d.remove()); done(); }
    };
    requestAnimationFrame(frame);
  });
}
function showTicks(layer, ids) {
  const ln = lanes.get(layer);
  ln.ticks.replaceChildren();
  for (const id of ids) {
    const x = BANK.x + 3 + (id / 65536) * (BANK.w - 6);
    el("line", { x1: x, x2: x, y1: ln.y + 5, y2: ln.y + BANK.h - 5, class: "tick" }, ln.ticks);
  }
}

// ---------- the row server: the expert bank in IndexedDB, looked up on the same machine ----------
const BANK_VER = "g1final-r4", BANK_MB = 17.8;  // 4 banks x 65,536 records x 68 bytes
let REC = 68;
const banks = new Map();  // fetch layer -> Uint8Array of 65,536 records
let banksReady = false;

function db() {
  return new Promise((ok, fail) => {
    const q = indexedDB.open("esp32llm", 1);
    q.onupgradeneeded = () => q.result.createObjectStore("banks");
    q.onsuccess = () => ok(q.result);
    q.onerror = () => fail(q.error);
  });
}
function idb(store, mode, fn) {
  return db().then((d) => new Promise((ok, fail) => {
    const t = d.transaction(store, mode), r = fn(t.objectStore(store));
    t.oncomplete = () => ok(r && r.result);
    t.onerror = () => fail(t.error);
  }));
}
async function loadBanksFromDB() {
  try {
    for (const l of dev.fetchLayers) {
      const buf = await idb("banks", "readonly", (s) => s.get(`${BANK_VER}:${l}`));
      if (!buf || buf.byteLength !== 65536 * REC) return false;
      banks.set(l, new Uint8Array(buf));
    }
    return true;
  } catch { return false; }
}
async function downloadBanks() {
  const go = $("go");
  go.disabled = true;
  try {
    const sizes = dev.fetchLayers.length * 65536 * REC;
    let got = 0;
    for (const l of dev.fetchLayers) {
      const r = await fetch(`bank/l${l}.bin`);
      if (!r.ok) throw new Error(`bank/l${l}.bin: HTTP ${r.status}`);
      const buf = new Uint8Array(65536 * REC), rd = r.body.getReader();
      let off = 0;
      for (;;) {
        const { done, value } = await rd.read();
        if (done) break;
        buf.set(value, off); off += value.length; got += value.length;
        $("status").textContent = `Downloading ${(got / 1e6).toFixed(1)} of ${(sizes / 1e6).toFixed(1)} MB`;
        go.textContent = `${Math.round(100 * got / sizes)}% of ${BANK_MB} MB`;
      }
      if (off !== buf.length) throw new Error(`bank/l${l}.bin arrived incomplete`);
      banks.set(l, buf);
    }
    let saved = true;
    try {
      await idb("banks", "readwrite", (s) => { s.clear(); for (const [l, b] of banks) s.put(b.buffer, `${BANK_VER}:${l}`); });
      if (navigator.storage && navigator.storage.persist) navigator.storage.persist();
    } catch { saved = false; }  // storage blocked or full: run from memory
    ready(saved);
  } catch (e) {
    $("status").textContent = `The download stopped (${e.message}). Press the button to try again.`;
    go.disabled = false;
  }
}
function ready(saved = true) {
  banksReady = true;
  $("status").textContent = saved ? "Ready. Bank saved in this browser." : "Ready. Bank kept in memory only.";
  out.textContent = "Press the button to write a story.";
  $("go").textContent = "Write a story";
  $("go").disabled = false;
}
function lookupRows(layer, ids) {  // what the row server does: copy 68-byte records, no arithmetic
  const bank = banks.get(layer), out = new Uint8Array(ids.length * REC);
  ids.forEach((id, k) => out.set(bank.subarray(id * REC, id * REC + REC), k * REC));
  return out;
}

// ---------- generation ----------
let dev, dense, running = false, stopReq = false, total = 0;
const out = $("out");
let reading = false;  // true while the prompt is read: slow motion only animates the words the model writes
const slow = () => $("slow").checked && !reduced && !reading;

async function fetchRows(layer, ids) {
  const ln = lanes.get(layer);
  for (const t of ln.ticks.children) t.classList.add("old");
  lightPath(layer, true);
  linkMsg.textContent = `Layer ${layer + 1} is waiting. It asks the server for ${ids.length} experts by number.`;
  if (slow()) { showTicks(layer, ids); await travel(layer, false, 400, false); }
  const t0 = performance.now();
  const b = lookupRows(layer, ids);                 // the row server: an instant lookup in the local copy
  await sleep(replyMs());                           // the simulated round trip on a home network
  const ms = performance.now() - t0;
  tokMs += ms;
  waitMs += ms;  // nothing runs during these trips
  total += b.length;
  ln.rtt.textContent = `${Math.round(ms)} ms`;
  linkMsg.textContent = `Layer ${layer + 1} got ${ids.length} rows back, ${(b.length / 1024).toFixed(1)} KB in ${Math.round(ms)} ms.`;
  if (slow()) await travel(layer, true, 450, true); else showTicks(layer, ids);
  lightPath(layer, false);
  b.ms = ms;  // measured round trip, without the slow-motion animation
  return b;
}

// the chip's time per token, split evenly over its layers and the output head
const share = () => CHIP_MS / (dev.L + 1);
async function onLayer(l) {
  setLayer(l);
  if (l === dev.RF) return;  // this layer's work runs inside fetchAll, while the reply travels
  await chipWork(share());
  if (slow()) await sleep(120);
}

async function fetchAll(list) {  // all fetch layers at once (four requests back to back on the board): one round trip
  for (const e of list) { for (const t of lanes.get(e.layer).ticks.children) t.classList.add("old"); lightPath(e.layer, true); }
  const n = list.reduce((a, e) => a + e.ids.length, 0), layers = list.map((e) => e.layer);
  linkMsg.textContent = `Layer 1 picked 64 experts for each of layers 2 to ${dev.L}, and asks for all ${n} in one round trip.`;
  if (slow()) { for (const e of list) showTicks(e.layer, e.ids); await travelAll(layers, false, 400, false); }
  const t0 = performance.now();
  const rows = list.map((e) => lookupRows(e.layer, e.ids));  // the row server: an instant lookup in the local copy
  let ms = 0;
  const d = replyMs();  // this token's reply time
  const reply = sleep(d).then(() => { ms = performance.now() - t0; });  // the reply on a home network
  if (slow()) linkMsg.textContent = `While the reply travels, layer ${dev.RF + 1} runs its attention.`;
  await chipWork(share());  // layer 2's attention, done while the reply travels
  await reply;
  // the chip keeps working while the reply travels: only the part longer than HIDE_MS is waiting
  tokMs += Math.max(0, d - HIDE_MS);  // the drawn reply time, not the timer's
  waitMs += Math.max(0, d - HIDE_MS);
  const bytes = rows.reduce((a, b) => a + b.length, 0);
  total += bytes;
  for (const e of list) lanes.get(e.layer).rtt.textContent = `${Math.round(ms)} ms`;
  linkMsg.textContent = `${n} rows came back together, ${(bytes / 1024).toFixed(1)} KB in ${Math.round(ms)} ms.`;
  if (slow()) await travelAll(layers, true, 450, true); else for (const e of list) showTicks(e.layer, e.ids);
  for (const e of list) lightPath(e.layer, false);
  rows.forEach((b) => { b.ms = ms; });
  return rows;
}

// the rival writes in its own monitor at its own board speed, paced like the expert model
function startStream(pre) {
  pre.replaceChildren();
  const promptSpan = document.createElement("span"), textNode = document.createTextNode(""), cursor = document.createElement("span");
  promptSpan.className = "prompt"; cursor.className = "cursor";
  pre.append(promptSpan, textNode, cursor);
  return { promptSpan, textNode, cursor };
}
async function runDense(promptText, temp, seed) {
  const pre = $("outD"), st = startStream(pre), rng = seeded(seed);
  dense.reset();
  const toks = dense.encode(promptText);
  let gen = 0, boardMs = 0;
  $("dRate").textContent = "-";
  for (let pos = 0; pos < MAX_POS - 1 && !stopReq; pos++) {
    const lg = await dense.step(toks[pos], pos);
    await sleep(DENSE_MS * pace);
    if (stopReq) break;
    let next;
    if (pos + 1 < toks.length) { next = toks[pos + 1]; st.promptSpan.textContent += dense.piece(toks[pos], next); continue; }
    if (gen === 0) await paceSet;  // start writing at the pace the expert model is shown at
    next = sample(lg, temp, rng);
    if (next === 1 || next === 2) break;
    toks.push(next); gen++; boardMs += DENSE_MS;
    st.textNode.textContent += dense.piece(toks[pos], next);
    $("dRate").textContent = (gen / (boardMs / 1000)).toFixed(1);
    pre.scrollTop = pre.scrollHeight;
  }
  st.cursor.remove();
}

async function run(promptText, temp) {
  running = true; stopReq = false; total = 0;
  let failed = false;
  const go = $("go");
  go.textContent = "Stop"; go.classList.add("stop");
  dev.reset();
  const { promptSpan, textNode, cursor } = startStream(out);
  const seed = (Math.random() * 2 ** 32) >>> 0, rng = seeded(seed);  // the same random draws for both models
  pace = 1;
  let paced; paceSet = new Promise((ok) => { paced = ok; });
  const rival = dense ? runDense(promptText, temp, seed).catch(() => {}) : Promise.resolve();
  const toks = dev.encode(promptText);
  let gen = 0, netMs = 0, netWait = 0, rtts = [];
  $("status").textContent = "Reading the start...";
  try {
    for (let pos = 0; pos < MAX_POS - 1 && !stopReq; pos++) {
      rtts = []; tokMs = 0; waitMs = 0;
      reading = pos + 1 < toks.length;
      const w0 = performance.now();
      const lg = await dev.step(toks[pos], pos, fetchRows, (l, ids, rows) => rtts.push(rows.ms), onLayer, fetchAll);
      if (stopReq) break;  // stopped in the middle of this token: do not print it
      setLayer(-1);
      await chipWork(share());  // the output head, which picks the next word piece
      const ratio = Math.max(1, (performance.now() - w0) / tokMs);  // wall time per board millisecond for this token
      if (!reading) { if (gen === 0) { pace = ratio; paced(); } else pace = 0.7 * pace + 0.3 * ratio; }  // keep the rival in step with what is shown
      let next;
      if (pos + 1 < toks.length) {
        next = toks[pos + 1];
        promptSpan.textContent += dev.piece(toks[pos], next);
      } else {
        next = sample(lg, temp, rng);
        if (next === 1 || next === 2) break;  // end of story
        toks.push(next);
        if (gen === 0) $("status").textContent = "Writing...";
        gen++;
        netMs += tokMs; netWait += waitMs;
        $("sWait").textContent = `${Math.round(100 * netWait / netMs)}%`;
        textNode.textContent += dev.piece(toks[pos], next);
        $("sTok").textContent = gen;
        // speed from the measured time per token: timed chip work + round trips + WiFi lag (no slow-motion pauses)
        $("sRate").textContent = (gen / (netMs / 1000)).toFixed(1);
      }
      $("sRtt").textContent = `${Math.round(rtts[0] || 0)} ms`;
      $("sBytes").textContent = `${((rtts.length * dev.FK * REC) / 1024).toFixed(1)} KB`;
      $("sTotal").textContent = total > 1e6 ? `${(total / 1048576).toFixed(2)} MB` : `${Math.round(total / 1024)} KB`;
      out.scrollTop = out.scrollHeight;
      if (slow()) await sleep(150);
    }
    if (!stopReq && dense) $("status").textContent = "Done. The dense model is still writing.";
    linkMsg.textContent = "";
  } catch (e) {
    failed = true;
    $("status").textContent = `${e.message} Press the button to try again.`;
    for (const l of lanes.keys()) lightPath(l, false);
    packet.setAttribute("visibility", "hidden");
  }
  reading = false; paced();
  setLayer(-1);
  cursor.remove();
  await rival;
  if (!failed) $("status").textContent = stopReq ? "Stopped." : "Done. Write another.";
  running = false;
  go.textContent = "Write a story"; go.classList.remove("stop");
}

// tooltips for the board and the server: both are simulated here, and the tip says how
const TIPS = [
  [{ x: 20, y: 30, width: 270, height: 338 }, "This ESP32 is simulated in your browser. It runs the firmware's own steps in " +
    "JavaScript, with the same int8 weights, int8 keys and 4-bit rows as the real board, and with randomness at 0 writes the same tokens as the board. " +
    "Each token takes 30.7 ms of chip time, the speed measured on the board."],
  [{ x: SV.x, y: SV.y, width: SV.w, height: SV.h }, "The row server is simulated in your browser too. The four expert " +
    "banks (17.8 MB) were downloaded once and saved here. A lookup copies the requested rows out of them, and each reply " +
    "is held back by the WiFi reply time you picked, so it arrives when it would on a home network."],
];
function addTips() {
  const tip = $("tip");
  const show = (text, x, y) => {
    tip.textContent = text; tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, x - w / 2))}px`;
    tip.style.top = `${y - h - 14 > 8 ? y - h - 14 : y + 18}px`;
  };
  const hide = () => { tip.hidden = true; };
  for (const [box, text] of TIPS) {
    const hit = el("rect", { ...box, class: "tiparea", tabindex: 0, role: "button", "aria-label": text }, svg);
    hit.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse") show(text, e.clientX, e.clientY); });
    hit.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") hide(); });
    hit.addEventListener("click", (e) => {
      if (!tip.hidden && tip.textContent === text) return hide();
      show(text, e.clientX, e.clientY);
    });
    hit.addEventListener("focus", () => { if (!hit.matches(":focus-visible")) return; const r = hit.getBoundingClientRect(); show(text, r.left + r.width / 2, r.top + 40); });
    hit.addEventListener("blur", hide);
  }
  addEventListener("scroll", hide, { passive: true });
  document.addEventListener("pointerdown", (e) => { if (!e.target.classList || !e.target.classList.contains("tiparea")) hide(); });
}

$("lag").addEventListener("change", showEstimate);
$("temp").addEventListener("input", (e) => { $("tempOut").textContent = Number(e.target.value).toFixed(1); });
$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!running) ($("slow").checked ? $("link") : $("out").closest(".serial")).scrollIntoView({ block: "nearest", behavior: reduced ? "auto" : "smooth" });
  if (!banksReady) { downloadBanks(); return; }
  if (running) { stopReq = true; wakeAll(); $("status").textContent = "Stopped."; return; }
  run($("prompt").value.trim(), Number($("temp").value));
});

(async () => {
  try {
    const r = await fetch("device.bin");
    if (!r.ok) throw new Error(`device.bin: HTTP ${r.status}`);
    dev = new Device(await r.arrayBuffer());
    fetch("dense.bin").then((d) => d.ok ? d.arrayBuffer() : null).then((b) => { if (b) dense = new Device(b); }).catch(() => {});
    REC = dev.REC;
    drawRig(dev);
    addTips();
    showEstimate();
    if (await loadBanksFromDB()) ready();
    else {
      $("status").textContent = "Expert bank not downloaded yet.";
      out.textContent = `The chip's own weights are loaded (${Math.round(dev.deviceBytes() / 1024)} KB). The row server ` +
        `needs its expert bank: ${BANK_MB} MB, downloaded once and kept in this browser's local database.`;
      $("go").textContent = `Download ${BANK_MB} MB`;
      $("go").disabled = false;
    }
  } catch (e) {
    $("status").textContent = `Could not load the chip's weights (${e.message}). Reload the page to try again.`;
  }
})();
