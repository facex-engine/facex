const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const {performance} = require('node:perf_hooks');

const [gluePath, weightsPath, baselinePath, candidatePath] = process.argv.slice(2);
if (!candidatePath) {
  throw Error('Usage: node compare_projection.cjs glue.js weights.bin baseline.wasm candidate.wasm');
}
const instantiate = require(path.resolve(gluePath));
const weights = fs.readFileSync(weightsPath);
const sha256 = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
const expectedWeights = process.env.EXPECTED_WEIGHTS_SHA256;
if (expectedWeights && sha256(weights) !== expectedWeights) throw Error('Unexpected weights');
const reps = Number(process.env.BENCH_N || 120);
if (!Number.isSafeInteger(reps) || reps < 2 || reps % 2 !== 0) {
  throw Error('Use an even BENCH_N >= 2');
}
const samples = 24;
let state = 456123;
function random() {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return state / 2 ** 32;
}
const inputs = Array.from({length: samples}, () =>
  Float32Array.from({length: 112 * 112 * 3}, () => random() * 2 - 1));
const baselineSha = '710a230c96a2b9fbe357a66b505046e513f5dab502fa5dbac5a821876f52b4bc';
async function load(filePath) {
  const wasm = fs.readFileSync(filePath);
  const module = await instantiate({wasmBinary: wasm});
  module.FS.writeFile('/weights.bin', weights);
  const init = module.cwrap('facex_init', 'number', ['string', 'string', 'string']);
  const handle = init('/weights.bin', null, null);
  if (!handle) throw Error('Failed to initialize ' + filePath);
  const input = module._malloc(inputs[0].byteLength);
  const output = module._malloc(512 * 4);
  if (!input || !output) throw Error('Could not allocate buffers');
  return {sha: sha256(wasm), bytes: wasm.length, run(inputData) {
    module.HEAPF32.set(inputData, input / 4);
    if (module._facex_embed(handle, input, output)) throw Error('Embedding failed');
    return module.HEAPF32.slice(output / 4, output / 4 + 512);
  }};
}
function quantile(values, q) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.ceil(q * sorted.length) - 1];
}
(async () => {
  const engines = [await load(baselinePath), await load(candidatePath)];
  if (engines[0].sha !== baselineSha) throw Error('Unexpected baseline WASM');
  const references = inputs.map(x => engines[0].run(x));
  if (!references.every(x => x.every(Number.isFinite))) throw Error('Nonfinite reference');
  if (new Set(references.map(x => sha256(Buffer.from(x.buffer)))).size !== samples) {
    throw Error('Fixture produces duplicated reference embeddings');
  }
  for (let i = 0; i < 24; i++) for (const engine of engines) engine.run(inputs[i]);
  let order = [];
  for (let i = 0; i < reps; i++) order.push(i & 1);
  for (let i = reps - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  let mismatches = [0, 0];
  const times = [[], []];
  for (let t = 0; t < reps; t++) {
    const index = t % samples;
    const expected = new Uint32Array(references[index].buffer);
    for (const j of [order[t], 1 - order[t]]) {
      const start = performance.now();
      const output = engines[j].run(inputs[index]);
      times[j].push(performance.now() - start);
      const bits = new Uint32Array(output.buffer);
      for (let k = 0; k < bits.length; k++) if (expected[k] !== bits[k]) mismatches[j]++;
    }
  }
  const pairedRatios = times[0].map((x,i) => times[1][i] / x);
  console.log(JSON.stringify({cpu: os.cpus()[0]?.model, arch: os.arch(), node: process.version,
    weights_sha256: sha256(weights), weights_bytes: weights.length, inputs: samples,
    benchmark: 'Prepared 112x112 RGB float32 input copy, embed, and 512-float output copy',
    reps_per_variant: reps, mismatches_per_variant: mismatches, paired_p50_ratio: quantile(pairedRatios, .5),
    variants: engines.map((e,i) => ({sha256: e.sha, size: e.bytes,
      p50_ms: quantile(times[i], .5), p95_ms: quantile(times[i], .95)}))}, null, 2));
  if (mismatches.some(n => n !== 0)) process.exitCode = 1;
})().catch(error => {console.error(error); process.exitCode = 1;});
