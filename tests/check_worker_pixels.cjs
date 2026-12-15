const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../wasm/worker.js'), 'utf8');
const worker = vm.createContext({
  Float32Array,
  Uint8Array,
  importScripts() {},
  facexDetectPixels(engines, rgb) { return rgb; },
});
vm.runInContext(source, worker);

const packed = Uint8Array.from({ length: 256 * 3 }, (_, i) => i % 256);
assert.strictEqual(worker.detect(packed, 256, 1), packed);

const values = [-Infinity, -2, -1, -0, 0, 1, 2, Infinity, NaN, -1e-30, 1e-30];
for (let i = 0; i < 256; i++) {
  values.push(i / 127.5 - 1);
  const half = (i + 0.5) / 127.5 - 1;
  values.push(half - 1e-7, half, half + 1e-7);
}
const pixels = Float32Array.from(values);
const expected = Uint8Array.from(pixels, x => Math.max(0, Math.min(255, Math.round((x + 1) * 127.5))));
assert.deepStrictEqual(worker.detect(pixels, pixels.length / 3, 1), expected);
