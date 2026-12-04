async () => {
  const button = id => document.getElementById(id);
  function check(ok, message) {
    if (!ok) throw new Error(message);
  }
  async function until(condition, message) {
    const deadline = performance.now() + 10000;
    while (!condition()) {
      if (performance.now() > deadline) throw new Error(message);
      await new Promise(resolve => setTimeout(resolve, 30));
    }
  }
  const camera = navigator.mediaDevices;
  const start = button('btnStart');
  const off = button('btnCameraOff');
  camera.getUserMedia = async () => { throw new DOMException('Denied', 'NotAllowedError'); };
  await start.onclick();
  check(!start.disabled && button('errorMsg').textContent.includes('Allow'), 'Retry camera permission');

  const source = document.createElement('canvas');
  source.width = source.height = 160;
  const context = source.getContext('2d');
  const raw = new Uint8Array(await (await fetch('/frame')).arrayBuffer());
  const image = context.createImageData(160, 160);
  for (let i = 0, j = 0; i < raw.length; i += 3, j += 4) {
    image.data.set(raw.subarray(i, i + 3), j);
    image.data[j + 3] = 255;
  }
  let resolveCamera;
  camera.getUserMedia = () => new Promise(resolve => { resolveCamera = resolve; });
  const pending = start.onclick();
  check(start.disabled, 'Prevent duplicate camera starts');
  off.click();
  const late = source.captureStream();
  resolveCamera(late);
  await pending;
  check(late.getTracks()[0].readyState === 'ended', 'Release late camera');

  let blank = false;
  const timer = setInterval(() => {
    if (blank) context.clearRect(0, 0, 160, 160);
    else context.putImageData(image, 0, 0);
  }, 40);
  try {
    const play = video.play;
    let failedStream;
    camera.getUserMedia = async () => (failedStream = source.captureStream(25));
    video.play = async () => { throw new Error('Playback interrupted'); };
    await start.onclick();
    check(!start.disabled && failedStream.getTracks()[0].readyState === 'ended', 'Release on playback failure');
    video.play = play;
    camera.getUserMedia = async () => source.captureStream(25);
    await start.onclick();
    await until(() => video.currentTime > 0 && overlay.width === 160, 'Camera playback');
    button('btnCapture').click();
    check(reference?.length === 512, 'Reference capture');
    button('btnVerify').click();
    await until(() => button('resultBar').textContent === 'Match', 'Live verification');
    await until(() => Number(button('vFps').textContent) > 0, 'Measured frame rate');
    check(Number.isFinite(Number(button('vSim').textContent)), 'Show a numeric cosine score');
    for (const id of ['vDet', 'vEmb']) {
      check(Number.isFinite(parseFloat(button(id).textContent)), 'Show inference timing');
    }
    const verify = sdk.verify;
    sdk.verify = () => ({multipleFaces: true});
    await until(() => button('resultBar').textContent === 'Keep only one face in view.', 'Multiple faces');
    check(button('vSim').textContent === '—', 'Clear ambiguous score');
    sdk.verify = verify;
    await until(() => button('resultBar').textContent === 'Match', 'Resume with one face');
    check(button('resultBar').getAttribute('role') === 'status', 'Announce result changes');
    Object.defineProperty(document, 'hidden', {configurable: true, value: true});
    document.dispatchEvent(new Event('visibilitychange'));
    delete document.hidden;
    check(!running && frameHandle === null && reference, 'Pause hidden tab and keep reference');
    button('btnVerify').click();
    blank = true;
    await until(() => button('resultBar').textContent === 'No face detected.', 'No face');
    check(button('vSim').textContent === '—' && !button('livenessDot').classList.contains('live'), 'Clear stale result');
    button('btnStop').click();
    check(!running && frameHandle === null, 'Cancel scheduled frame');
    button('btnClear').click();
    check(!reference && !refCtx.getImageData(0, 0, 112, 112).data.some(Boolean), 'Clear reference');
    const track = video.srcObject.getTracks()[0];
    off.click();
    check(track.readyState === 'ended' && !video.srcObject, 'Stop camera');
    await start.onclick();
    video.srcObject.getTracks()[0].dispatchEvent(new Event('ended'));
    check(!video.srcObject && !start.disabled, 'Recover after disconnection');
    await start.onclick();
    const last = video.srcObject.getTracks()[0];
    window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: true}));
    check(last.readyState === 'ended' && !sdk.ready && start.disabled, 'Release on page hide');
    window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}));
    await until(() => sdk.ready && !start.disabled, 'Restore after navigation');
  } finally {
    clearInterval(timer);
    off.click();
    delete camera.getUserMedia;
  }
  return 'Camera lifecycle and verification passed';
}
