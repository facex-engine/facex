/* Optional frame processor for the mask demo. Submit one frame at a time. */
class MaskEmbeddingPool {
  constructor(sdk, workerCount, options = {}) {
    if (!Number.isInteger(workerCount) || workerCount < 1 || workerCount > 4) {
      throw new RangeError('Expected between one and four embedding workers');
    }
    const base = options.wasmBaseUrl ?? sdk.wasmBaseUrl;
    this._wasmBase = base ? new URL(base.replace(/\/?$/, '/'), document.baseURI).href : null;
    this._workerUrl = new URL(options.workerUrl ?? 'mask-embed-worker.js', document.baseURI).href;
    this._weightsUrl = new URL(options.embWeightsUrl ?? sdk.embWeightsUrl ?? 'edgeface_xs_fp32.bin',
                               document.baseURI).href;
    this._sdk = sdk;
    this._limit = workerCount;
    this._slots = [];
    this._busy = false;
    this._closed = false;
    this.fallbackReason = '';
  }

  get workerHeapBytes() { return this._slots.map(slot => slot.heapBytes); }

  _request(slot, message, transfer = []) {
    return new Promise((resolve, reject) => {
      const worker = slot.worker;
      const finish = (callback, value) => {
        clearTimeout(timer);
        slot.abort = null;
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        callback(value);
      };
      const abort = error => finish(reject, error);
      const timer = setTimeout(() => abort(new Error('Embedding worker timed out')), 30000);
      slot.abort = abort;
      worker.onmessage = ({data}) => {
        if (data?.type === 'error') abort(new Error(data.message));
        else finish(resolve, data);
      };
      worker.onerror = event => abort(new Error(event.message || 'Embedding worker failed'));
      worker.onmessageerror = () => abort(new Error('Invalid embedding worker message'));
      try {
        worker.postMessage(message, transfer);
      } catch (error) {
        abort(error);
      }
    });
  }

  _release(error) {
    for (const slot of this._slots) {
      slot.abort?.(error);
      slot.worker.terminate();
    }
    this._slots = [];
  }

  close() {
    this._closed = true;
    this._release(new Error('Embedding pool closed'));
  }

  async process(source) {
    if (this._closed) throw new Error('Embedding pool closed');
    if (this._busy) throw new Error('An embedding frame is already in progress');
    this._busy = true;
    try {
      const sdk = this._sdk;
      const faces = sdk.detect(source);
      if (!faces.length) return {faces, embeddings: []};
      // Keep this frame even if the video advances while a worker is loading.
      const frame = sdk._frame();
      const crop = face => sdk._align(frame, face, sdk._cropCtx);
      const serial = () => ({faces, embeddings: faces.map(face => sdk.embed(crop(face)))});
      if (faces.length === 1 || this.fallbackReason) return serial();

      const embeddings = new Array(faces.length);
      let next = 0;
      const consume = async lane => {
        let slot = this._slots[lane];
        if (!slot) {
          slot = {worker: new Worker(this._workerUrl), abort: null, heapBytes: 0};
          this._slots[lane] = slot;
          const init = await this._request(slot, {type: 'init', wasmBaseUrl: this._wasmBase,
                                                  embWeightsUrl: this._weightsUrl});
          if (init?.type !== 'ready') throw new Error('Unexpected worker startup reply');
          slot.heapBytes = init.heapBytes;
        }
        while (!this._closed && !this.fallbackReason && next < faces.length) {
          const i = next++;
          const rgba = crop(faces[i]).data;
          const pixels = new Float32Array(112 * 112 * 3);
          for (let j = 0, k = 0; j < rgba.length; j += 4) {
            pixels[k++] = rgba[j] / 127.5 - 1;
            pixels[k++] = rgba[j + 1] / 127.5 - 1;
            pixels[k++] = rgba[j + 2] / 127.5 - 1;
          }
          const reply = await this._request(slot, {type: 'embed', pixels}, [pixels.buffer]);
          if (reply?.type !== 'emb' || !(reply.emb instanceof Float32Array) || reply.emb.length !== 512) {
            throw new Error('Invalid embedding worker result');
          }
          slot.heapBytes = reply.heapBytes;
          embeddings[i] = reply.emb;
        }
      };

      try {
        await Promise.all(Array.from({length: Math.min(faces.length, this._limit)}, (_, i) => consume(i)));
        if (this._closed) throw new Error('Embedding pool closed');
        return {faces, embeddings};
      } catch (error) {
        if (this._closed) throw error;
        this.fallbackReason = error.message || 'Embedding worker failed';
        this._release(error);
        return serial();
      }
    } finally {
      this._busy = false;
    }
  }
}
