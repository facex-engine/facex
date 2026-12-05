async () => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  check(checkWasmSimd(), 'SIMD support');
  // Hold the cache write open while callers use and transfer their own bytes.
  const realPut = putCached;
  const realFetch = globalThis.fetch;
  let releaseWrite, written;
  const gate = new Promise(resolve => { releaseWrite = resolve; });
  let downloads = 0;
  let writes = 0;
  try {
    putCached = (key, bytes) => {
      writes++;
      written = gate.then(() => realPut(key, bytes));
      return written;
    };
    globalThis.fetch = (...args) => { downloads++; return realFetch(...args); };
    const progress = [];
    const failing = loadWeightsCached('/frame?shared', 'shared', () => { throw Error('listener'); });
    const isolated = failing.then(() => false, error => error.message === 'listener');
    const pair = Promise.all([
      loadWeightsCached('/frame?shared', 'shared'),
      loadWeightsCached(new URL('/frame?shared', location.href).href, 'shared',
        (loaded, total) => progress.push([loaded, total]))
    ]);
    let deadline;
    let a, b;
    try {
      [a, b] = await Promise.race([pair, new Promise((_, reject) => {
        deadline = setTimeout(() => reject(Error('Waited for cache persistence')), 3000);
      })]);
    } finally {
      clearTimeout(deadline);
    }
    check(await isolated, 'Isolate a failing progress listener');
    check(a.length && a.buffer !== b.buffer, 'Independent buffers');
    const first = b[0];
    a[0] ^= 255;
    structuredClone(a.buffer, {transfer: [a.buffer]});
    const late = await loadWeightsCached('/frame?shared', 'shared');
    check(late[0] === first && b[0] === first, 'Safe mutation and transfer');
    check(progress.length && progress.at(-1).every(n => n === b.length), 'Final progress');
    check(downloads === 1 && writes === 1, 'One download and one write');
    releaseWrite();
    await written;
    const saved = await getCached(['shared', new URL('/frame?shared', location.href).href]);
    check(new Uint8Array(saved)[0] === first, 'Persist unmodified bytes');

    putCached = async () => { throw Error('Storage full'); };
    await Promise.all([
      loadWeightsCached('/frame?one', 'different'),
      loadWeightsCached('/frame?two', 'different'),
      loadWeightsCached('/frame?one', 'another')
    ]);
    check(downloads === 4, 'Keep different URLs and keys separate');
    await loadWeightsCached('/frame?one', 'different');
    check(downloads === 5, 'Release shared bytes after a failed write');
    globalThis.fetch = async () => new Response(null, {status: 503});
    const results = await Promise.allSettled([
      loadWeightsCached('/frame?retry', 'retry'),
      loadWeightsCached('/frame?retry', 'retry')
    ]);
    check(results.every(r => r.status === 'rejected' && r.reason.message.includes('503')), 'Shared failure');
    globalThis.fetch = realFetch;
    check((await loadWeightsCached('/frame?retry', 'retry')).length === b.length, 'Retry after failure');
  } finally {
    releaseWrite();
    putCached = realPut;
    globalThis.fetch = realFetch;
  }
  const urls = {detWeightsUrl: '/det.bin', embWeightsUrl: '/emb.bin', wasmBaseUrl: '/wasm'};
  const pending = [];
  let closed = 0;
  indexedDB.open = () => {
    const request = {result: {close() { closed++; }}};
    pending.push(request);
    if (pending.length === 1) queueMicrotask(() => request.onblocked?.());
    return request;
  };
  let timer;
  try {
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('Blocked cache stalled the download')), 5000);
    });
    const downloads = Promise.all([
      loadWeightsCached('/frame', 'detector'),
      loadWeightsCached('/frame', 'embedder', () => {})
    ]);
    const frames = await Promise.race([downloads, timeout]);
    check(frames.every(bytes => bytes.length === 160 * 160 * 3), 'Network fallback');
    check(pending.length === 2, 'Skip writes behind a blocked open');
    pending[0].onsuccess();
    pending[1].onerror();
    check(closed === 1, 'Close the late cache connection');
  } finally {
    clearTimeout(timer);
    delete indexedDB.open;
  }

  const original = await loadWeightsCached('/frame', 'cache');
  const fetchFrame = globalThis.fetch;
  try {
    globalThis.fetch = () => { throw new Error('Unexpected download on cache hit'); };
    const cached = await loadWeightsCached('/frame', 'cache');
    check(cached.length === original.length && cached.every((v, i) => v === original[i]), 'Cached bytes');
  } finally {
    globalThis.fetch = fetchFrame;
  }

  const sdk = new FaceXSDK(urls);
  const loading = sdk.load();
  check(loading === sdk.load(), 'Concurrent load');
  await loading;
  const raw = new Uint8Array(await (await fetch('/frame')).arrayBuffer());
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 160;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(160, 160);
  for (let i = 0, j = 0; j < raw.length; i += 4, j += 3) {
    image.data.set(raw.subarray(j, j + 3), i);
    image.data[i + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  const {faces, embeddings} = sdk.process(canvas);
  check(faces.length === 1 && Math.abs(faces[0].score - 0.913699) < 0.0001, 'Face geometry from native reference');
  check(embeddings[0].length === 512 && embeddings[0].every(Number.isFinite), 'Embedding shape');
  const ref = sdk.captureReference(canvas);
  check(sdk.verify(canvas, ref.embedding).similarity > 0.99999, 'Self verification');
  check(ref.alignedCanvas !== sdk.captureReference(canvas).alignedCanvas, 'Independent reference captures');
  for (let y = 0; y < 160; y++) for (let x = 0; x < 160; x++) {
    const p = (y * 160 + x) * 4;
    image.data[p] = x;
    image.data[p + 1] = y;
  }
  ctx.putImageData(image, 0, 0);
  const rotated = REF_POINTS.map(([x, y]) => [140 - y, x + 3]);
  const aligned = alignFace(ctx, 160, 160, rotated, ref.alignedCanvas.getContext('2d'));
  const k = (70 * 112 + 40) * 4;
  check(aligned.data[k] === 70 && aligned.data[k + 1] === 43, 'Inverse rotation and translation');
  await sdk.close();
  check(!sdk.ready, 'Close releases native handles');
  await sdk.load();
  await sdk.close();
  const worker = new Worker('/wasm/worker.js');
  function send(message) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Worker timeout for ' + message.type)), 20000);
      worker.onerror = e => { clearTimeout(timer); reject(new Error(e.message)); };
      worker.onmessage = e => {
        clearTimeout(timer);
        e.data.type === 'error' ? reject(new Error(e.data.message)) : resolve(e.data);
      };
      worker.postMessage(message);
    });
  }
  try {
    check((await send({type: 'init', ...urls})).type === 'ready', 'Worker load');
    const reply = await send({type: 'detect', pixels: raw, W: 160, H: 160});
    check(reply.faces.length === 1 && reply.faces[0].score === faces[0].score, 'Worker detection');
    const {emb} = await send({type: 'embed', pixels: new Float32Array(112 * 112 * 3)});
    check(emb.length === 512 && emb.some(x => x !== 0), 'Worker embedding');
  } finally {
    worker.terminate();
  }
  return {faces: faces.length, confidence: faces[0].score, dimensions: embeddings[0].length};
}
