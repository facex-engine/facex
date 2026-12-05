async () => {
  function check(ok, message) {
    if (!ok) throw new Error(message);
  }
  function throws(fn, pattern) {
    try { fn(); } catch (error) {
      if (pattern.test(error.message)) return;
      throw error;
    }
    throw new Error('Expected ' + pattern);
  }

  const urls = {detWeightsUrl: '/det.bin', embWeightsUrl: '/emb.bin', wasmBaseUrl: '/wasm'};
  const sdk = new FaceXSDK({...urls, singleFaceOnly: true});
  throws(() => { sdk.threshold = NaN; }, /threshold/);
  throws(() => new FaceXSDK({threshold: 2}), /threshold/);
  let nested;
  sdk.onProgress = message => {
    if (message.startsWith('Loading')) nested = sdk.load();
  };
  const first = sdk.load();
  await first;
  check(first === nested, 'Progress callback must share the pending load');
  await sdk.close();
  sdk.onProgress = () => {};
  const operations = [sdk.load(), sdk.close(), sdk.load()];
  check(operations[2] === sdk.load(), 'Reload must be shared');
  await Promise.all(operations);
  check(sdk.ready, 'Reload after pending close');

  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 112;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = 'red';
  ctx.fillRect(0, 0, 112, 112);
  sdk.detect(canvas);
  const rgb = sdk._rgb;
  ctx.clearRect(0, 0, 112, 112);
  sdk.detect(canvas);
  check(rgb === sdk._rgb && !rgb.some(Boolean), 'Transparent frames must replace earlier pixels');
  ctx.fillRect(13, 17, 40, 39);
  const target = document.createElement('canvas').getContext('2d');
  const pairs = alignFace(ctx, 112, 112, REF_POINTS, target);
  const flat = alignFace(ctx, 112, 112, REF_POINTS.flat(), target);
  check(flat.data.some((v, i) => i % 4 === 0 && v), 'Alignment must preserve visible pixels');
  target.putImageData = () => { throw new Error('Unexpected crop paint'); };
  alignFacePixels(ctx.getImageData(0, 0, 112, 112), REF_POINTS, target, false);
  check(flat.data.every((v, i) => v === pairs.data[i]), 'Flat landmark alignment');
  throws(() => alignFace(ctx, 112, 112, [], ctx), /five landmarks/);
  throws(() => alignFace(ctx, 112, 112, Array(5).fill([NaN, 1]), ctx), /finite/);
  const embedding = sdk.embed(flat);
  const pixels = sdk._pixels;
  check(sdk.embed(flat) !== embedding && pixels === sdk._pixels, 'Reuse input and own output');
  sdk.detect = () => [{}, {}];
  check(sdk.captureReference(canvas) === null, 'Ambiguous enrollment');
  const result = sdk.verify(canvas, embedding);
  check(result.multipleFaces && !result.match, 'Ambiguous verification');
  await sdk.close();
  check(!sdk._rgb && !sdk._pixels && !sdk._source.width, 'Release frame storage');

  for (const embed of [false, true]) {
    const freed = [];
    let calls = 0;
    const engine = {
      _malloc() {
        if (++calls === 2) throw new Error('Allocation interrupted');
        return 16;
      },
      _free(ptr) { freed.push(ptr); }
    };
    const run = () => embed
      ? facexEmbedPixels({fx: engine}, new Float32Array(112 * 112 * 3))
      : facexDetectPixels({det: engine}, new Uint8Array(3), 1, 1);
    throws(run, /Allocation interrupted/);
    check(freed.length === 1 && freed[0] === 16, 'Release first allocation');
    const heap = new ArrayBuffer(200000);
    engine.HEAPU8 = new Uint8Array(heap);
    engine.HEAPF32 = new Float32Array(heap);
    engine._malloc = size => size > 2048 || size === 3 ? 16 : 160000;
    engine.HEAPF32[40000] = NaN;
    engine._detect_run = () => 1;
    engine._facex_embed = () => 0;
    throws(run, /Nonfinite/);
    engine._detect_run = () => 0.5;
    if (!embed) throws(run, /detection failed/);
  }
  const saved = {DetectModule, FaceXModule, loadWeightsCached};
  const events = [];
  const model = handle => ({
    FS: {
      writeFile: path => events.push('write ' + path),
      unlink: path => events.push('remove ' + path)
    },
    cwrap: () => () => handle,
    _detect_free: id => events.push('free ' + id),
    _facex_free: id => events.push('free ' + id)
  });
  async function rejects(promise, expected) {
    try { await promise; } catch (error) {
      if (error.message.includes(expected)) return;
      throw error;
    }
    throw new Error('Expected ' + expected);
  }
  try {
    DetectModule = () => model(1);
    FaceXModule = () => model(0);
    loadWeightsCached = () => new Uint8Array();
    await rejects(sdk.load(), 'Empty model weights');
    check(!events.length, 'Empty weights must not reach the native file system');
    loadWeightsCached = () => new Uint8Array([1]);
    await rejects(sdk.load(), 'Embedder initialization failed');
    check(events.join(',') === 'write /det.bin,remove /det.bin,write /emb.bin,remove /emb.bin,free 1',
      'Release temporary files and partially initialized detector');
    FaceXModule = () => model(2);
    sdk.onProgress = message => { if (message === 'Ready') throw new Error('Callback failed'); };
    await rejects(sdk.load(), 'Callback failed');
    check(!sdk.ready && events.slice(-2).join(',') === 'free 1,free 2', 'Release on callback failure');
    sdk.onProgress = null;
    await sdk.load();
    await sdk.close();
  } finally {
    DetectModule = saved.DetectModule;
    FaceXModule = saved.FaceXModule;
    loadWeightsCached = saved.loadWeightsCached;
  }
  return 'SDK lifecycle, alignment, buffers and invalid native replies passed';
}
