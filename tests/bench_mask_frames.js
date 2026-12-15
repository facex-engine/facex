// Replay paused video frames. Decode, seeking and browser presentation are outside the timer.
async () => {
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
    async run(rounds, inspect) {
      const samples = [];
      const outputs = [];
      const cosSim = sdk.cosSim;
      let scores = [];
      if (inspect) {
        sdk.cosSim = function(a, b) {
          const score = cosSim.call(this, a, b);
          scores.push(score);
          return score;
        };
      }
      try {
        for (let i = 0; i < rounds; i++) {
          const frame = i % 6;
          const time = (frame + 0.5) / 5;
          if (video.currentTime !== time) {
            await eventAfter('seeked', () => { video.currentTime = time; });
          }
          scores = [];
          const start = performance.now();
          callback(start, {mediaTime: time, presentedFrames: i + 1});
          samples.push(performance.now() - start);
          if (inspect) {
            const source = sdk._sourceCtx.getImageData(0, 0, video.videoWidth, video.videoHeight);
            const digest = await crypto.subtle.digest('SHA-256', source.data);
            const pixels = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
            outputs.push({pixels, scores, mask: maskEl.style.cssText, faces: hud.firstElementChild.textContent});
          }
        }
      } finally {
        if (inspect) sdk.cosSim = cosSim;
      }
      return {samples, outputs};
    },
  };
}
