const assert = require('node:assert/strict');
const { checkBrowserSupport } = require('../wasm/simd_check.js');

const cameraIssue = 'Camera API not available (HTTPS required)';
for (const [navigator, expected] of [
  [undefined, [cameraIssue]],
  [{ mediaDevices: {} }, [cameraIssue]],
  [{ mediaDevices: { getUserMedia: true } }, [cameraIssue]],
  [{ mediaDevices: { getUserMedia() { throw new Error('Unexpected camera request'); } } }, []],
]) {
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: navigator });
  assert.deepEqual(checkBrowserSupport(), expected);
}

globalThis.WebAssembly = undefined;
assert.deepEqual(checkBrowserSupport(), ['WebAssembly not supported']);
