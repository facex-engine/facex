const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../wasm/demo_mask.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = {};
const document = {
  getElementById(id) { return elements[id] ??= { style: {} }; },
  createElement() { return { style: {} }; },
  querySelectorAll() { return []; },
};
const layer = document.getElementById('maskLayer');
Object.assign(layer, { clientWidth: 100, clientHeight: 100, appendChild(el) { this.mask = el; } });
const video = document.getElementById('video');
Object.assign(video, { videoWidth: 100, videoHeight: 100 });

let faces = [];
let detections = 0;
let embeddings = 0;
let now = 0;
function frameQueue() {
  const pending = new Map();
  let id = 0;
  return {
    pending,
    request(fn) { pending.set(++id, fn); return id; },
    cancel(key) { assert.ok(pending.delete(key)); },
    fire() {
      for (const [key, fn] of pending) {
        pending.delete(key);
        return fn();
      }
    },
  };
}
const displayFrames = frameQueue();
class TestSDK {
  async load() {}
  captureReference() { return { embedding: 'reference' }; }
  detect() { detections++; now += 2; return faces; }
  process() {
    const found = this.detect();
    embeddings += found.length;
    now += 3 * found.length;
    return { faces: found, embeddings: found.map(face => face.similarity) };
  }
  cosSim(score, reference) {
    assert.equal(reference, 'reference');
    return score;
  }
}

const context = vm.createContext({
  document, FaceXSDK: TestSDK, URLSearchParams, location: { search: '' }, performance: { now: () => now },
  requestAnimationFrame: displayFrames.request,
  cancelAnimationFrame: displayFrames.cancel,
});
vm.runInContext(script, context);
vm.runInContext('startLoop()', context);

function face(x, size, similarity) {
  return { x1: x, y1: 0, x2: x + size, y2: size, kps: [x, 2, x + 2, 2, x + 1, 4], similarity };
}
function tick(nextFaces, expectedEmbeddings) {
  faces = nextFaces;
  detections = embeddings = 0;
  displayFrames.fire();
  assert.equal(detections, 1, 'Each tick detects exactly once');
  assert.equal(embeddings, expectedEmbeddings);
  assert.match(elements.hud.innerHTML, new RegExp('faces: ' + faces.length + '<'));
}

const large = face(5, 20, 0.4);
const small = face(30, 10, 0.9);
tick([small, large], 0);
assert.equal(layer.mask.style.left, '94px');

elements.btnLock.onclick();
tick([large, small], 2);
assert.equal(layer.mask.style.left, '69px');
assert.equal(layer.mask.style.opacity, '1');
assert.match(elements.hud.innerHTML, /id: 0\.90/);
assert.match(elements.hud.innerHTML, /analysis: 8 ms/);

tick([face(35, 12, 0.3)], 1);
assert.equal(layer.mask.style.opacity, '0');
assert.match(elements.hud.innerHTML, /no match/);
tick([], 0);
assert.equal(layer.mask.style.opacity, '0');

elements.btnUnlock.onclick();
tick([large, small], 0);
assert.equal(layer.mask.style.opacity, '1');
assert.equal(layer.mask.style.left, '94px');

function checkRestart(queue) {
  assert.equal(queue.pending.size, 1);
  const stale = queue.pending.values().next().value;
  elements.btnStop.onclick();
  assert.equal(queue.pending.size, 0);
  vm.runInContext('startLoop(); startLoop()', context);
  detections = 0;
  stale();
  assert.equal(detections, 0, 'A callback from the previous stream must stay idle');
  assert.equal(queue.pending.size, 1, 'Only one loop may own the next frame');
  queue.fire();
  assert.equal(detections, 1);
}
checkRestart(displayFrames);
elements.btnStop.onclick();

const videoFrames = frameQueue();
video.requestVideoFrameCallback = videoFrames.request;
video.cancelVideoFrameCallback = videoFrames.cancel;
vm.runInContext('startLoop()', context);
assert.equal(displayFrames.pending.size, 0);
detections = 0;
for (let i = 0; i < 60; i++) {
  displayFrames.fire();
  if (i % 3 === 0) videoFrames.fire();
}
assert.equal(detections, 20, 'Only presented video frames trigger analysis');
checkRestart(videoFrames);
elements.btnStop.onclick();
assert.equal(videoFrames.pending.size, 0);

async function checkWorkerLoop() {
  const queue = frameQueue();
  delete video.requestVideoFrameCallback;
  delete video.cancelVideoFrameCallback;
  const pools = [];
  class TestPool {
    constructor(sdk, count) {
      assert.ok(sdk instanceof TestSDK);
      assert.equal(count, 2);
      pools.push(this);
    }
    process(source) {
      assert.equal(source, video);
      return new Promise((resolve, reject) => {
        this.finish = () => resolve({ faces: [small], embeddings: [small.similarity] });
        this.fail = () => reject(new Error('worker unavailable'));
      });
    }
    close() {
      this.closed = true;
      if (this.rejectOnClose) this.fail();
    }
  }
  const workerContext = vm.createContext({
    document, FaceXSDK: TestSDK, URLSearchParams, location: { search: '?workers=2' },
    MaskEmbeddingPool: TestPool, performance: { now: () => now },
    requestAnimationFrame: queue.request, cancelAnimationFrame: queue.cancel,
  });
  vm.runInContext(script, workerContext);
  const start = () => vm.runInContext('startLoop()', workerContext);
  start();
  await queue.fire();
  assert.equal(pools.length, 0, 'Unlocked frames run without a pool');
  elements.btnLock.onclick();
  let work = queue.fire();
  assert.equal(pools.length, 1);
  assert.equal(queue.pending.size, 0, 'No frames queue behind an outstanding match');
  pools[0].finish();
  await work;
  assert.match(elements.hud.innerHTML, /id: 0\.90/);

  const previousHUD = elements.hud.innerHTML;
  for (const settle of ['finish', 'fail']) {
    work = queue.fire();
    const old = pools.at(-1);
    const count = pools.length;
    old.rejectOnClose = settle === 'fail';
    elements.btnUnlock.onclick();
    assert.equal(old.closed, true, 'Unlock releases workers while a frame is pending');
    elements.btnLock.onclick();
    now += 20;
    // One worker resolves late. The other has already rejected on close.
    if (settle === 'finish') old.finish();
    await work;
    assert.equal(elements.hud.innerHTML, previousHUD);
    assert.match(elements.status.textContent, /locked to your face/);
    assert.equal(queue.pending.size, 1);
    const fresh = queue.fire();
    assert.equal(pools.length, count + 1);
    pools.at(-1).finish();
    await fresh;
  }
  elements.btnUnlock.onclick();
  assert.equal(pools.at(-1).closed, true, 'Unlock also releases an idle pool');
  const released = pools.length;
  await queue.fire();
  assert.equal(pools.length, released);
  elements.btnLock.onclick();

  work = queue.fire();
  const stopped = pools.at(-1);
  elements.btnStop.onclick();
  assert.equal(stopped.closed, true);
  start();
  const restarted = queue.fire();
  const active = pools.at(-1);
  assert.notStrictEqual(stopped, active);
  stopped.finish();
  await work;
  assert.equal(elements.hud.innerHTML, '');
  assert.equal(queue.pending.size, 0, 'Old completion cannot resume a stopped loop');
  active.fail();
  await restarted;
  assert.match(elements.status.textContent, /Using the main thread/);
  assert.equal(active.closed, true);
  faces = [large];
  embeddings = 0;
  await queue.fire();
  assert.equal(embeddings, 1, 'Failed worker matching falls back on the next frame');
  assert.match(elements.hud.innerHTML, /id: 0\.40/);
  assert.strictEqual(pools.at(-1), active);
  elements.btnStop.onclick();

  start();
  const recovered = queue.fire();
  const recovering = pools.at(-1);
  recovering.fallbackReason = 'failed to load weights';
  recovering.finish();
  await recovered;
  assert.equal(recovering.closed, true);
  assert.match(elements.status.textContent, /Using the main thread.*failed to load weights/);
  assert.match(elements.hud.innerHTML, /id: 0\.90/, 'Use the recovered frame before returning to serial');
  await queue.fire();
  assert.match(elements.hud.innerHTML, /id: 0\.40/);
  assert.strictEqual(pools.at(-1), recovering);
  elements.btnStop.onclick();
}
checkWorkerLoop().catch(error => { console.error(error); process.exitCode = 1; });
