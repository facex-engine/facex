// Replay paused video frames. Decode, seeking and browser presentation are outside the timer.
async () => {
  const tracked = [];
  const NativeWorker = window.Worker;
  window.Worker = class extends NativeWorker {
    constructor(url, ...options) {
      super(url, ...options);
      if (!new URL(url, location.href).pathname.endsWith('/mask-embed-worker.js')) return;
      const record = {ready: false, embeddings: 0};
      tracked.push(record);
      this.addEventListener('message', ({data}) => {
        if (data.type === 'ready') {
          record.ready = true;
          if (Number.isFinite(data.heapBytes)) record.heapBytes = data.heapBytes;
        } else if (data.type === 'emb' && data.emb instanceof Float32Array) {
          record.embeddings++;
        } else if (data.type === 'error') {
          record.error = data.message;
        }
      });
    }
  };
  const onVideoFrame = video.requestVideoFrameCallback?.bind(video);
  let callback;
  window.requestAnimationFrame = fn => { callback = fn; return 1; };
  video.requestVideoFrameCallback = fn => { callback = fn; return 1; };
  video.autoplay = false;
  video.preload = 'auto';
  startLoop();

  async function eventAfter(name, action) {
    await new Promise((resolve, reject) => {
      const controller = new AbortController();
      const options = {once: true, signal: controller.signal};
      const timer = setTimeout(() => finish(new Error('Video timeout: ' + name)), 10000);
      function finish(error) {
        clearTimeout(timer);
        controller.abort();
        if (error) reject(error); else resolve();
      }
      video.addEventListener(name, () => finish(), options);
      video.addEventListener('error', () => finish(new Error(video.error.message)), options);
      action();
    });
  }

  async function seekFrame(time, index) {
    if (video.currentTime === time) return;
    if (!onVideoFrame) {
      await eventAfter('seeked', () => { video.currentTime = time; });
      return;
    }
    // A seek can finish before the paused frame reaches the compositor.
    const presented = new Promise((resolve, reject) => {
      let handle;
      const timeout = setTimeout(() => {
        video.cancelVideoFrameCallback(handle);
        reject(new Error('Video did not present frame ' + index));
      }, 10000);
      const check = (_, metadata) => {
        if (Math.floor(metadata.mediaTime * 5 + 0.01) === index) {
          clearTimeout(timeout);
          resolve();
        } else {
          handle = onVideoFrame(check);
        }
      };
      handle = onVideoFrame(check);
    });
    await Promise.all([presented, eventAfter('seeked', () => { video.currentTime = time; })]);
  }

  async function sha256(bytes) {
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
  }

  let clipUrl;
  window.maskBench = {
    async scene(count) {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      const clip = await fetch('/' + count + '.mp4');
      if (!clip.ok) throw new Error('Could not load benchmark clip');
      clipUrl = URL.createObjectURL(await clip.blob());
      await eventAfter('loadeddata', () => { video.src = clipUrl; });
      video.pause();
    },
    async run(rounds, inspect, profile = false) {
      const samples = [];
      const outputs = [];
      const cosSim = sdk.cosSim;
      const stageMethods = {
        detect: 'detect', readback: '_frame', alignment: '_align', embedding: 'embed', similarity: 'cosSim',
      };
      const originals = {};
      const profiles = [];
      let stages;
      let parentStage;
      if (profile) {
        for (const [stage, method] of Object.entries(stageMethods)) {
          originals[method] = sdk[method];
          sdk[method] = function(...args) {
            const parent = parentStage;
            parentStage = stage;
            const start = performance.now();
            try {
              return originals[method].apply(this, args);
            } finally {
              const elapsed = performance.now() - start;
              stages[stage] += elapsed;
              if (parent) stages[parent] -= elapsed;
              parentStage = parent;
            }
          };
        }
      }
      let scores, vectors;
      for (const worker of tracked) worker.embeddings = 0;
      if (inspect) {
        sdk.cosSim = function(a, b) {
          const score = cosSim.call(this, a, b);
          if (!(a instanceof Float32Array) || a.length !== 512) throw new Error('Invalid embedding');
          vectors.push(a.slice());
          scores.push(score);
          return score;
        };
      }
      try {
        for (let i = 0; i < rounds; i++) {
          const frame = i % 6;
          const time = (frame + 0.5) / 5;
          await seekFrame(time, frame);
          if (inspect) {
            scores = [];
            vectors = [];
          }
          if (profile) stages = Object.fromEntries(Object.keys(stageMethods).map(stage => [stage, 0]));
          const start = performance.now();
          const completion = callback(start, {mediaTime: time, presentedFrames: i + 1});
          if (completion && typeof completion.then === 'function') await completion;
          const elapsed = performance.now() - start;
          samples.push(elapsed);
          if (profile) {
            stages.other = elapsed - Object.values(stages).reduce((sum, ms) => sum + ms, 0);
            profiles.push(stages);
          }
          if (inspect) {
            const source = sdk._sourceCtx.getImageData(0, 0, video.videoWidth, video.videoHeight);
            const pixels = await sha256(source.data);
            const embeddings = await Promise.all(vectors.map(sha256));
            outputs.push({pixels, scores, embeddings, mask: maskEl.style.cssText, faces: hud.firstElementChild.textContent});
          }
        }
      } finally {
        if (inspect) sdk.cosSim = cosSim;
        Object.assign(sdk, originals);
      }
      return {samples, outputs, profiles, workers: tracked};
    },
  };
}
