/* Recognition worker for the mask demo. Each worker owns one model instance. */
importScripts('facex.js', 'cache.js', 'facex-sdk.js');

let loading;
async function openModel({embWeightsUrl, wasmBaseUrl}) {
  const config = wasmBaseUrl ? {locateFile: file => new URL(file, wasmBaseUrl).href} : {};
  const [fx, bytes] = await Promise.all([
    FaceXModule(config),
    loadWeightsCached(embWeightsUrl, 'embedder'),
  ]);
  fx.FS.writeFile('/emb.bin', bytes);
  try {
    const init = fx.cwrap('facex_init', 'number', ['string', 'string', 'string']);
    const embedder = init('/emb.bin', null, null);
    if (!embedder) throw new Error('Embedder initialization failed');
    return {fx, embedder};
  } finally {
    fx.FS.unlink('/emb.bin');
  }
}

onmessage = async ({data}) => {
  try {
    if (data.type === 'init') {
      loading ??= openModel(data);
      const {fx} = await loading;
      postMessage({type: 'ready', heapBytes: fx.HEAPF32.byteLength});
      return;
    }
    if (data.type !== 'embed' || !loading) throw new Error('Unexpected embedding request');
    const engines = await loading;
    const emb = facexEmbedPixels(engines, data.pixels);
    postMessage({type: 'emb', emb, heapBytes: engines.fx.HEAPF32.byteLength}, [emb.buffer]);
  } catch (error) {
    postMessage({type: 'error', message: error.message});
  }
};
