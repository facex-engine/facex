const assert = require('node:assert/strict');
const { alignFace, alignFacePixels } = require('../wasm/align.js');

const points = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                [41.5493, 92.3655], [70.7299, 92.2041]];
const image = (width, height) => ({ width, height, data: new Uint8ClampedArray(width * height * 4) });
const frame = image(112, 112);
for (let i = 0; i < frame.data.length; i++) {
  frame.data[i] = i % 4 === 3 ? 255 : i % 251;
}
let reads = 0;
let writes = 0;
const src = { getImageData() { reads++; return frame; } };
const dst = { createImageData: image, putImageData() { writes++; } };
const invalid = [
  null, [], points.slice(0, 4), [...points, points[0]], Array(5),
  ...[null, [1], [1, 2, 3], ['1', 2], [NaN, 0], [0, Infinity]].map(p => [...points.slice(0, 4), p]),
];
for (const landmarks of invalid) {
  assert.throws(() => alignFace(src, 112, 112, landmarks, dst), RangeError);
  assert.throws(() => alignFacePixels(frame, landmarks, dst), RangeError);
}
assert.equal(reads, 0);
assert.equal(writes, 0);
assert.deepEqual(alignFace(src, 112, 112, points, dst).data, frame.data);
assert.deepEqual(alignFacePixels(frame, points, dst).data, frame.data);
assert.equal(reads, 1);
assert.equal(writes, 2);
