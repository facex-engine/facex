"""Exercise the distributed browser assets and worker using known model weights."""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("embedder", type=Path)
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "wasm").symlink_to(ROOT / "wasm", target_is_directory=True)
        (root / "frame").symlink_to(ROOT / "tests/test_face_160.raw")
        (root / "det.bin").symlink_to(args.detector.resolve(strict=True))
        (root / "emb.bin").symlink_to(args.embedder.resolve(strict=True))
        scripts = ("detect", "facex", "align", "cache", "simd_check", "facex-sdk")
        (root / "index.html").write_text("".join(f'<script src="/wasm/{s}.js"></script>' for s in scripts))
        handler = functools.partial(SimpleHTTPRequestHandler, directory=directory)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(executable_path=args.chromium)
                    page = browser.new_page()
                    page.goto(f"http://127.0.0.1:{server.server_port}")
                    print(page.evaluate((ROOT / "tests/browser_sdk_smoke.js").read_text()))
                    print(page.evaluate((ROOT / "tests/browser_sdk_limits.js").read_text()))
                    page.route("**/wasm/yunet_fp32.bin", lambda route: route.fulfill(path=args.detector))
                    page.route("**/wasm/edgeface_xs_fp32.bin", lambda route: route.fulfill(path=args.embedder))
                    page.route("**/wasm/yunet_fp32.bin", lambda route: route.fulfill(status=503), times=1)
                    page.goto(f"http://127.0.0.1:{server.server_port}/wasm/demo.html")
                    page.locator("#btnRetry").wait_for(state="visible")
                    assert page.get_by_role("alert").is_visible()
                    page.locator("#btnRetry").click()
                    page.wait_for_function("sdk.ready", timeout=30000)
                    demo = (ROOT / "tests/browser_demo_smoke.js").read_text()
                    print(page.evaluate(demo))
                    page.add_init_script("HTMLVideoElement.prototype.requestVideoFrameCallback = undefined")
                    page.reload()
                    page.wait_for_function("sdk.ready && !videoFrames", timeout=30000)
                    print("Animation fallback", page.evaluate(demo))
                    browser.close()
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
