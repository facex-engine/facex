"""Compare completed mask demo callbacks in a browser on identical paused video frames."""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
POSITIONS = [(40, 50), (245, 50), (455, 50), (120, 270), (380, 270)]


def make_clip(directory, count):
    tile = Image.frombytes("RGB", (160, 160), (ROOT / "tests/test_face_160.raw").read_bytes())
    positions = POSITIONS
    if count == 1:
        tile = tile.resize((320, 320))
        positions = [(160, 80)]
    frames = []
    for i in range(6):
        canvas = Image.new("RGB", (640, 480))
        for x, y in positions:
            canvas.paste(tile, (x + 2 * i, y + i))
        frames.append(canvas.tobytes())
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "640x480", "-r", "5", "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-threads", "1", "-crf", "12", "-g", "1", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(directory / f"{count}.mp4"),
    ], input=b"".join(frames), check=True)


def verify_workers(stats, expected, replies):
    if (len(stats) != expected or sum(w["embeddings"] for w in stats) != replies or
            any(not w["ready"] or w["embeddings"] == 0 or w.get("error") for w in stats)):
        raise RuntimeError(f"Expected {expected} active workers and {replies} replies, observed {stats}")


def benchmark(browser, url, rounds, profile, workers):
    pages = {}
    driver = (ROOT / "tests/bench_mask_frames.js").read_text()
    for revision in ("before", "after"):
        page = browser.new_page(viewport={"width": 1000, "height": 800})
        query = f"?workers={workers}" if revision == "after" and workers else ""
        page.goto(f"{url}/{revision}/demo.html{query}")
        page.wait_for_function("sdk?.ready || document.querySelector('#status').classList.contains('error')")
        if not page.evaluate("sdk.ready"):
            raise RuntimeError(page.locator("#status").text_content())
        page.evaluate(driver)
        pages[revision] = page
    reference = None
    for count in (1, 5):
        outputs = []
        for revision, page in pages.items():
            page.evaluate("n => maskBench.scene(n)", count)
            if reference is None:
                reference = page.evaluate("() => Array.from(sdk.captureReference(video).embedding)")
            page.evaluate("v => { refEmbedding = Float32Array.from(v); }", reference)
            parallel = bool(workers and revision == "after" and count == 5)
            if parallel:
                # The pool starts lazily at the first multi-face frame.
                startup = page.evaluate("() => maskBench.run(1, false)")
                print(json.dumps({"first_multiface_callback_ms": startup["samples"][0],
                                  "requested_workers": workers}), flush=True)
            result = page.evaluate("() => maskBench.run(6, true)")
            worker_stats = result["workers"]
            verify_workers(worker_stats, workers if parallel else 0, count * 6 if parallel else 0)
            if parallel:
                print(json.dumps({"observed_workers": worker_stats}), flush=True)
            unique_frames = len({frame["pixels"] for frame in result["outputs"]})
            if unique_frames != 6:
                raise RuntimeError(f"Expected six distinct {revision} frames, decoded {unique_frames}")
            for output in result["outputs"]:
                if len(output["scores"]) != count or output["faces"] != f"faces: {count}":
                    raise RuntimeError(f"Expected {count} faces, observed {output}")
            outputs.append(result["outputs"])
        if outputs[0] != outputs[1]:
            for index, (before, after) in enumerate(zip(*outputs)):
                if before != after:
                    raise RuntimeError(f"{count} faces, frame {index}: before={before}, after={after}")
        samples = {key: [] for key in pages}
        for i in range(rounds):
            for key in list(pages)[::1 if i % 2 == 0 else -1]:
                result = pages[key].evaluate("() => maskBench.run(6, false)")
                parallel = bool(workers and key == "after" and count == 5)
                verify_workers(result["workers"], workers if parallel else 0, count * 6 if parallel else 0)
                samples[key].extend(result["samples"])
        summary = {key: {"p50_ms": statistics.median(values),
                         "p95_ms": sorted(values)[math.ceil(.95 * len(values)) - 1]}
                   for key, values in samples.items()}
        print(json.dumps({"faces": count, "compared_frames": 6, "mismatches": 0,
                          "samples_per_version": rounds * 6, **summary}), flush=True)
        if profile:
            for key, page in pages.items():
                data = page.evaluate("n => maskBench.run(n, false, true)", rounds * 6)
                means = {stage: statistics.mean(frame[stage] for frame in data["profiles"])
                         for stage in data["profiles"][0]}
                print(json.dumps({"profile": key, "faces": count, "frames": len(data["profiles"]),
                                  "mean_frame_ms": statistics.mean(data["samples"]),
                                  "mean_stage_ms_per_frame": means}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("embedder", type=Path)
    parser.add_argument("--baseline", type=Path, help="Previous demo HTML. Defaults to the current demo.")
    parser.add_argument("--workers", type=int, choices=range(0, 5), default=0,
                        help="Request embedding workers only on the candidate page")
    parser.add_argument("--baseline-assets", type=Path,
                        help="Directory with the previous facex-sdk.js and align.js")
    parser.add_argument("--profile", action="store_true",
                        help="Time SDK stages in separate passes after each paired benchmark")
    parser.add_argument("--browser", choices=["chromium", "webkit"], default="chromium")
    parser.add_argument("--executable", help="Browser executable override")
    parser.add_argument("--rounds", type=int, default=8, help="Six frames per round per revision")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for revision, demo in (("before", args.baseline or ROOT / "wasm/demo_mask.html"), ("after", ROOT / "wasm/demo_mask.html")):
            assets = root / revision
            assets.mkdir()
            (assets / "demo.html").symlink_to(demo.resolve(strict=True))
            for source in (ROOT / "wasm").iterdir():
                if source.suffix not in {".js", ".wasm"}:
                    continue
                if revision == "before" and args.baseline_assets and source.name in {"facex-sdk.js", "align.js"}:
                    source = args.baseline_assets / source.name
                (assets / source.name).symlink_to(source.resolve(strict=True))
            for name, source in (("yunet_fp32.bin", args.detector), ("edgeface_xs_fp32.bin", args.embedder)):
                (assets / name).symlink_to(source.resolve(strict=True))
        for count in (1, 5):
            make_clip(root, count)
        handler = functools.partial(SimpleHTTPRequestHandler, directory=directory)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    browser = getattr(playwright, args.browser).launch(executable_path=args.executable)
                    print(json.dumps({"browser": args.browser, "version": browser.version,
                                      "platform": platform.platform(), "cpu": platform.machine()}), flush=True)
                    benchmark(browser, f"http://127.0.0.1:{server.server_port}", args.rounds, args.profile, args.workers)
                    browser.close()
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
