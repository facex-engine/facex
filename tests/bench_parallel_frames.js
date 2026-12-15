async rounds => {
  const options = {detWeightsUrl: '/det.bin', embWeightsUrl: '/emb.bin', wasmBaseUrl: '/wasm'};
  const sdk = new FaceXSDK(options);
  const workers = [];
  function request(worker, message, transfer = []) {
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error('Worker reply timed out')), 30000);
      worker.onerror = e => { clearTimeout(timeout); reject(new Error(e.message)); };
      worker.onmessage = ({data}) => {
        clearTimeout(timeout);
        if (data.type === 'error') reject(new Error(data.message));
        else resolve(data);
      };
      worker.postMessage(message, transfer);
    });
  }

  function normalized(image) {
    const pixels = new Float32Array(112 * 112 * 3);
    for (let i = 0, j = 0; i < image.data.length; i += 4) {
      pixels[j++] = image.data[i] / 127.5 - 1;
      pixels[j++] = image.data[i + 1] / 127.5 - 1;
      pixels[j++] = image.data[i + 2] / 127.5 - 1;
    }
    return pixels;
  }

  async function process(canvas, lanes) {
    if (!lanes) return sdk.process(canvas);
    const faces = sdk.detect(canvas);
    const frame = sdk._frame();
    const embeddings = new Array(faces.length);
    let next = 0;
    async function consume(worker) {
      while (next < faces.length) {
        const i = next++;
        const image = sdk._align(frame, faces[i], sdk._cropCtx);
        const pixels = normalized(image);
        const reply = await request(worker, {type: 'embed', pixels}, [pixels.buffer]);
        embeddings[i] = reply.emb;
      }
    }
    await Promise.all(workers.slice(0, lanes).map(consume));
    return {faces, embeddings};
  }

  function select(result, reference) {
    let best = 0.3, winner = -1;
    result.embeddings.forEach((embedding, i) => {
      const score = sdk.cosSim(embedding, reference);
      if (score > best) { best = score; winner = i; }
    });
    return winner;
  }

  function check(actual, winner, oracle) {
    if (JSON.stringify(actual.faces) !== oracle.faces || winner !== oracle.winner) {
      throw new Error('Face geometry, order or selected index changed');
    }
    for (let i = 0; i < actual.embeddings.length; i++) {
      const emb = actual.embeddings[i];
      const words = new Uint32Array(emb.buffer, emb.byteOffset, emb.length);
      if (words.length !== 512 || !words.every((value, j) => value === oracle.words[i][j])) {
        throw new Error('Embedding bits changed for face ' + i);
      }
    }
  }

  try {
    await sdk.load();
    const workerInitMs = [];
    for (let i = 0; i < 4; i++) {
      const start = performance.now();
      const worker = new Worker('/wasm/benchmark-worker.js');
      workers.push(worker);
      if ((await request(worker, {type: 'init', ...options})).type !== 'ready') throw new Error('Worker init');
      workerInitMs.push(performance.now() - start);
    }
    const raw = await (await fetch('/frames')).arrayBuffer();
    const frameSize = 640 * 480 * 4;
    if (raw.byteLength !== 6 * frameSize) throw new Error('Bad frame fixture');
    const frames = Array.from({length: 6}, (_, i) => {
      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      const rgba = new Uint8ClampedArray(raw, i * frameSize, frameSize);
      canvas.getContext('2d').putImageData(new ImageData(rgba, 640, 480), 0, 0);
      return canvas;
    });
    const reference = sdk.captureReference(frames[0]).embedding;
    const oracle = frames.map(frame => {
      const r = sdk.process(frame);
      if (r.faces.length !== 5) throw new Error('Expected five faces, got ' + r.faces.length);
      return {faces: JSON.stringify(r.faces), winner: select(r, reference),
              words: r.embeddings.map(e => new Uint32Array(e.buffer, e.byteOffset, e.length))};
    });
    const modes = [0, 1, 2, 4];
    const samples = new Map(modes.map(k => [k, []]));
    for (let round = -1; round < rounds; round++) {
      for (let offset = 0; offset < modes.length; offset++) {
        const lanes = modes[(offset + round + 1) % modes.length];
        for (let i = 0; i < frames.length; i++) {
          const start = performance.now();
          const result = await process(frames[i], lanes);
          const winner = select(result, reference);
          const elapsed = performance.now() - start;
          check(result, winner, oracle[i]);
          if (round >= 0) samples.get(lanes).push(elapsed);
        }
      }
    }
    const timings = Object.fromEntries(modes.map(k => {
      const a = samples.get(k).sort((x, y) => x - y);
      return [k, {p50_ms: (a[a.length / 2 - 1] + a[a.length / 2]) / 2,
                  p95_ms: a[Math.ceil(a.length * 0.95) - 1]}];
    }));
    const workerHeapBytes = await Promise.all(workers.map(w => request(w, {type: 'benchmarkMemory'})));
    const mainHeapBytes = {detector: sdk._engines.det.HEAPU8.byteLength,
                           embedder: sdk._engines.fx.HEAPF32.byteLength};
    return {hardwareConcurrency: navigator.hardwareConcurrency, workerInitMs, workerHeapBytes,
            mainHeapBytes, uniqueFrames: 6, facesPerFrame: 5,
            timedFramesPerMode: rounds * 6, mismatches: 0, timings};
  } finally {
    for (const worker of workers) worker.terminate();
    await sdk.close();
  }
}
