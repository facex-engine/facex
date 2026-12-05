/*
 * cache.js — IndexedDB weight caching for FaceX WASM.
 * Concurrent callers share a download. IndexedDB persistence is best effort.
 */

const CACHE_DB = 'facex-cache';
const CACHE_STORE = 'weights';
const CACHE_VERSION = 1;

const pendingOpens = new Set();
let cacheBlocked = false;

function openCacheDB() {
  return new Promise((resolve, reject) => {
    if (cacheBlocked) {
      reject(new Error('Weight cache open blocked'));
      return;
    }
    const req = indexedDB.open(CACHE_DB, CACHE_VERSION);
    pendingOpens.add(reject);
    function finish() {
      pendingOpens.delete(reject);
      if (!pendingOpens.size) cacheBlocked = false;
    }
    req.onupgradeneeded = () => {
      req.result.createObjectStore(CACHE_STORE);
    };
    req.onblocked = () => {
      // Detector and embedder opens can queue together. Only the first may report blocking.
      cacheBlocked = true;
      for (const fail of pendingOpens) fail(new Error('Weight cache open blocked'));
    };
    req.onsuccess = () => {
      if (cacheBlocked) req.result.close();
      else resolve(req.result);
      finish();
    };
    req.onerror = () => {
      finish();
      reject(req.error);
    };
  });
}

async function getCached(key) {
  const db = await openCacheDB();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(CACHE_STORE, 'readonly');
      const req = tx.objectStore(CACHE_STORE).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

async function putCached(key, data) {
  const db = await openCacheDB();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction(CACHE_STORE, 'readwrite');
      tx.oncomplete = () => resolve();
      tx.onabort = tx.onerror = () => reject(tx.error);
      tx.objectStore(CACHE_STORE).put(data, key);
    });
  } finally {
    db.close();
  }
}

// One transfer per cache key and URL in this page or worker. Each consumer
// owns its bytes and may transfer or mutate them even while storage is busy.
const weightLoads = new Map();

function notifyWeightProgress(entry, loaded, total) {
  for (const listener of [...entry.listeners]) {
    try {
      listener.progress?.(loaded, total);
    } catch (error) {
      entry.listeners.delete(listener);
      listener.reject(error);
    }
  }
}

async function fetchWeights(url, entry) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Weight request failed with status ' + response.status);
  if (!response.body || ![...entry.listeners].some(listener => listener.progress)) {
    return new Uint8Array(await response.arrayBuffer());
  }

  const total = parseInt(response.headers.get('content-length')) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    if (loaded !== total) notifyWeightProgress(entry, loaded, total);
  }
  const data = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    data.set(chunk, offset);
    offset += chunk.length;
  }
  return data;
}

async function fillWeightLoad(id, key, entry) {
  function forget() {
    if (weightLoads.get(id) === entry) weightLoads.delete(id);
  }
  try {
    const cached = await getCached(key).catch(() => null);
    const data = cached ? new Uint8Array(cached) : await fetchWeights(key[1], entry);
    entry.data = data;
    if (cached) {
      forget();
    } else {
      // Bridge the gap before the transaction commits. A stalled write must
      // not keep an entry in the lookup table indefinitely.
      const expiry = setTimeout(forget, 15000);
      const finish = () => { clearTimeout(expiry); forget(); };
      putCached(key, data.buffer).then(finish, finish);
    }
    notifyWeightProgress(entry, data.length, data.length);
    for (const listener of entry.listeners) {
      listener.resolve(cached && entry.listeners.size === 1 ? data : data.slice());
    }
  } catch (error) {
    forget();
    for (const listener of entry.listeners) listener.reject(error);
  } finally {
    entry.listeners.clear();
  }
}

/**
 * Return independent bytes as soon as they are available. Persistence is
 * best effort and may finish after the caller starts using the model.
 * @param {string} url
 * @param {string} key
 * @param {function} [onProgress]
 * @returns {Promise<Uint8Array>}
 */
async function loadWeightsCached(url, key, onProgress) {
  const absolute = new URL(url, globalThis.document?.baseURI || globalThis.location.href).href;
  const cacheKey = [key, absolute];
  const id = JSON.stringify(cacheKey);
  let entry = weightLoads.get(id);
  if (entry?.data) {
    onProgress?.(entry.data.length, entry.data.length);
    return entry.data.slice();
  }
  return new Promise((resolve, reject) => {
    const listener = {resolve, reject, progress: onProgress};
    if (entry) {
      entry.listeners.add(listener);
      return;
    }
    entry = {listeners: new Set([listener])};
    weightLoads.set(id, entry);
    fillWeightLoad(id, cacheKey, entry);
  });
}

if (typeof module !== 'undefined' && module.exports) module.exports = {loadWeightsCached};
