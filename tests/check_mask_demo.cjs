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
        fn();
        return;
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
  document, FaceXSDK: TestSDK, performance: { now: () => now },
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
