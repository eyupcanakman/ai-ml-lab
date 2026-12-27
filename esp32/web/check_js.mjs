// Node check: the JS port must reproduce the firmware/NumPy tokens (fw/model_expected.json).
import fs from "fs";
import { Device, sample } from "./site/esp32llm/model.js";
const toAB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const dev = new Device(toAB(fs.readFileSync(process.env.DEV || "site/esp32llm/device.bin")));
const banks = {};
for (const l of dev.fetchLayers) banks[l] = fs.readFileSync(`rowsrv/bank_l${l}.bin`);
const fetchRows = async (l, ids) => {
  const R = dev.REC, out = new Uint8Array(ids.length * R);
  ids.forEach((id, k) => out.set(banks[l].subarray(id * R, id * R + R), k * R));
  return out;
};
const exp = JSON.parse(fs.readFileSync(process.env.EXP || "../fw/model_expected.json"));
const enc = dev.encode("Once upon a time");
console.log("prompt ids", JSON.stringify(enc), "expected", JSON.stringify(exp.tokens.slice(0, exp.nprompt)));
let toks = [...enc], text = "", match = 0, gen = 0, t0 = performance.now();
for (let i = 0; i < exp.tokens.length - 1; i++) {
  const lg = await dev.step(toks[i], i, fetchRows);
  if (i >= enc.length - 1) { const nx = sample(lg, 0); toks.push(nx); gen++; if (nx === exp.tokens[i + 1]) match++; }
  text += dev.piece(toks[i], toks[i + 1]);
}
console.log(text);
console.log(`match ${match}/${gen}, ${((performance.now() - t0) / (exp.tokens.length - 1)).toFixed(2)} ms per token compute, device bytes ${dev.deviceBytes()}`);
