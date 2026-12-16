'use strict';

const assert = require('node:assert/strict');
const {LivenessDetector} = require('../wasm');

for (const historySize of [-1, 0, 1, 9, 10.5, NaN, Infinity, -Infinity, null, '10', true, {}, [10]]) {
  assert.throws(() => new LivenessDetector({historySize}), {
    name: 'RangeError',
    message: /historySize/,
  });
}

const face = {x1: 0, y1: 0, x2: 10, y2: 10, kps: [1, 1, 9, 1, 5, 5, 2, 8, 8, 8]};
for (const [options, size] of [[{}, 30], [{historySize: 10}, 10], [{historySize: 11}, 11]]) {
  const detector = new LivenessDetector(options);
  // One initial displacement makes eviction observable through public results.
  detector.update({...face, x1: 9, x2: 19});
  for (let frame = 2; frame < 10; frame++) {
    assert.equal(detector.update(face).reason, 'Collecting frames...');
  }
  assert.equal(detector.update(face).details.motion, 1);
  for (let frame = 11; frame <= size; frame++) {
    assert.equal(detector.update(face).details.motion, 9 / (frame - 1));
  }
  assert.equal(detector.update(face).details.motion, 0);
  detector.reset();
  assert.equal(detector.update(face).reason, 'Collecting frames...');
}
