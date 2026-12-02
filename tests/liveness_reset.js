const assert = require('node:assert/strict');
const {LivenessDetector} = require('../wasm/liveness.js');

const options = {blinkThreshold: 0.6};
const open = {x1: 0, y1: 0, x2: 80, y2: 80, kps: [20, 20, 60, 20, 40, 48, 25, 65, 55, 65]};
const closed = {...open, kps: [20, 20, 60, 20, 40, 24, 25, 65, 55, 65]};

for (const completeBlink of [true, false]) {
  const detector = new LivenessDetector(options);
  for (let i = 0; i < 10; i++) detector.update(open);
  detector.update(closed);
  if (completeBlink) assert.equal(detector.update(open).details.blinks, 1);

  const fresh = new LivenessDetector(options);
  assert.deepEqual(detector.update(null), fresh.update(null));
  const frames = [...Array(10).fill(open), closed, open];
  for (const face of frames) {
    assert.deepEqual(detector.update(face), fresh.update(face));
  }
}
