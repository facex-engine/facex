const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const script = fs.readFileSync(path.join(__dirname, '../wasm/mask-pool.js'), 'utf8');
const vector = value => {
  const out = new Float32Array(512);
  out[0] = value;
  return out;
};

function fixture() {
  const workers = [], timers = new Set(), events = [];
  class Worker {
    constructor() { this.pending = null; this.dead = false; workers.push(this); }
    postMessage(message, transfer) {
      assert.equal(this.dead, false);
      assert.equal(this.pending, null, 'At most one request per worker');
      if (message.type === 'embed') assert.strictEqual(transfer[0], message.pixels.buffer);
      this.pending = message;
    }
    step() {
      const m = this.pending;
      this.pending = null;
      if (m.type === 'init') this.onmessage({data: {type: 'ready', heapBytes: 1000}});
      else this.onmessage({data: {type: 'emb', emb: vector(m.pixels[0]), heapBytes: 2000}});
    }
    terminate() { this.dead = true; }
  }
  const context = vm.createContext({
    Worker, URL, Float32Array, document: {baseURI: 'https://test.invalid/wasm/demo_mask.html'},
    setTimeout(fn) { timers.add(fn); return fn; },
    clearTimeout(fn) { timers.delete(fn); },
  });
  const Pool = vm.runInContext(script + '\nMaskEmbeddingPool', context);
  const sdk = {
    marker: 0,
    detect(ids) { events.push('detect'); return ids; },
    _frame() { events.push('capture'); return this.marker; },
    _align(frame, id) {
      const data = new Uint8ClampedArray(112 * 112 * 4);
      data[0] = frame + id;
      return {data};
    },
    embed(image) { events.push('serial'); return vector(image.data[0] / 127.5 - 1); },
  };
  return {pool: new Pool(sdk, 3), sdk, workers, timers, events};
}

const turn = () => new Promise(resolve => setImmediate(resolve));
const scores = result => Array.from(result.embeddings, e => e[0]);
const expected = ids => ids.map(v => Math.fround(v / 127.5 - 1));

async function main() {
  const {pool, sdk, workers, timers, events} = fixture();
  assert.equal((await pool.process([])).embeddings.length, 0);
  assert.deepEqual(scores(await pool.process([7])), expected([7]));
  assert.equal(workers.length, 0);
  assert.deepEqual(events, ['detect', 'detect', 'capture', 'serial']);

  sdk.marker = 10;
  const pending = pool.process([1, 2, 3, 4, 5]);
  assert.equal(workers.length, 3);
  await assert.rejects(pool.process([1]), /already in progress/);
  sdk.marker = 100;
  // Release lanes in reverse order to exercise asynchronous output ordering.
  while (workers.some(w => w.pending)) {
    for (const worker of [...workers].reverse()) if (worker.pending) worker.step();
    await turn();
  }
  assert.deepEqual(scores(await pending), expected([11, 12, 13, 14, 15]));
  assert.deepEqual(Array.from(pool.workerHeapBytes), [2000, 2000, 2000]);
  assert.equal(timers.size, 0);

  const count = events.filter(e => e === 'detect').length;
  const failed = pool.process([1, 2]);
  sdk.marker = 20;
  workers[0].onerror({message: 'Model failure'});
  assert.deepEqual(scores(await failed), expected([101, 102]));
  assert.equal(pool.fallbackReason, 'Model failure');
  assert.equal(events.filter(e => e === 'detect').length, count + 1);
  assert.ok(workers.every(w => w.dead));
  assert.equal(timers.size, 0);
  assert.deepEqual(scores(await pool.process([1, 2])), expected([21, 22]));
  assert.equal(workers.length, 3);
  pool.close();
  pool.close();
  await assert.rejects(pool.process([1, 2]), /closed/);

  const other = fixture();
  const initializing = other.pool.process([1, 2]);
  assert.equal(other.workers.length, 2);
  other.pool.close();
  await assert.rejects(initializing, /closed/);
  assert.ok(other.workers.every(w => w.dead));
  assert.equal(other.timers.size, 0);
  assert.ok(!other.events.includes('serial'));

  const timeout = fixture();
  const stalled = timeout.pool.process([2, 4]);
  timeout.timers.values().next().value();
  assert.deepEqual(scores(await stalled), expected([2, 4]));
  assert.match(timeout.pool.fallbackReason, /timed out/);
  assert.equal(timeout.timers.size, 0);
  assert.ok(timeout.workers.every(w => w.dead));
}

main().catch(error => { console.error(error); process.exitCode = 1; });
