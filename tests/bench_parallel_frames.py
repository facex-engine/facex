"""Compare serial face embeddings with a bounded pool of warmed browser workers."""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright

from bench_mask_frames import ROOT, make_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("embedder", type=Path)
    parser.add_argument("--browser", choices=("chromium", "webkit"), default="chromium")
    parser.add_argument("--executable")
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        assets = root / "wasm"
        assets.mkdir()
        for asset in (ROOT / "wasm").iterdir():
            if asset.suffix in {".js", ".wasm"}:
                (assets / asset.name).symlink_to(asset)
        (assets / "benchmark-worker.js").write_text("""
importScripts('worker.js');
const forward = onmessage;
onmessage = event => {
  if (event.data.type === 'benchmarkMemory') {
    postMessage({detector: engines.det.HEAPU8.byteLength, embedder: engines.fx.HEAPF32.byteLength});
  } else {
    forward(event);
  }
};
""")
        (root / "det.bin").symlink_to(args.detector.resolve(strict=True))
        (root / "emb.bin").symlink_to(args.embedder.resolve(strict=True))
        scripts = ("detect", "facex", "align", "cache", "facex-sdk")
        (root / "index.html").write_text("".join(f'<script src="/wasm/{s}.js"></script>' for s in scripts))
        make_clip(root, 5)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(root / "5.mp4"),
                        "-pix_fmt", "rgba", "-f", "rawvideo", "-threads", "1", str(root / "frames")],
                       check=True)
        handler = functools.partial(SimpleHTTPRequestHandler, directory=directory)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    browser = getattr(playwright, args.browser).launch(executable_path=args.executable)
                    page = browser.new_page()
                    page.goto(f"http://127.0.0.1:{server.server_port}")
                    driver = (ROOT / "tests/bench_parallel_frames.js").read_text()
                    result = page.evaluate(driver, args.rounds)
                    print(json.dumps({"browser": args.browser, "version": browser.version, **result}), flush=True)
                    browser.close()
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
