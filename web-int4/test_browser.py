"""Exercise the offline player in Chromium or run timed decoder loops."""

import argparse
import functools
import http.server
import json
import statistics
import subprocess
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from launch import Player


def smoke(page, root, evidence):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "console",
        lambda event: print(event.text[:200]) if event.type == "error" else None,
    )
    page.on(
        "request",
        lambda request: (
            errors.append(request.url) if not request.url.startswith(root) else None
        ),
    )
    page.goto(root)
    page.locator(".bench.ready, .bench.error").wait_for(timeout=60000)
    assert page.inner_text("#status") == "Ready", page.inner_text("#notice")

    def submit(text):
        page.fill("#question", text)
        page.click("#run")
        page.locator("#question:not([readonly])").wait_for()
        return page.inner_text("#answer")

    page.click(".examples button:nth-of-type(2)")
    assert page.input_value("#question") == "What is an island?"
    first = submit("WHAT IS AN ISLAND?")
    print("Reply", first, "tok/s", page.inner_text("#rate"))
    assert first and not page.is_visible("#notice")
    for width, height in [(1200, 940), (375, 840), (320, 740)]:
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        if evidence:
            page.screenshot(path=evidence / f"player-{width}.png", full_page=True)
    page.set_viewport_size({"width": 1100, "height": 900})
    submit("😊")
    assert "printable" in page.inner_text("#notice")
    submit("one " * 800)
    assert "512" in page.inner_text("#notice")
    page.fill("#question", "the " * 200)
    page.click("#run")
    page.locator("#question[readonly]").wait_for()
    page.click("#run")
    page.locator("#question:not([readonly])").wait_for()
    assert page.inner_text("#status") == "Stopped", (
        page.inner_text("#status"),
        page.inner_text("#answer")[:40],
        page.is_visible("#notice"),
    )
    assert first == submit("What is án island? 😊")
    assert not errors, errors
    print(
        "Normalisation, reset, limits, stop, mobile layout and local-only requests passed"
    )


def bench(page, root, parity):
    page.goto(root + "empty")
    result = page.evaluate(
        """parity => new Promise((resolve,reject)=>{
        const w=new Worker('test-worker.js',{type:'module'});
        w.onmessage=({data})=>{w.terminate();resolve(data)};
        w.onerror=e=>reject(e.message);
        w.postMessage({parity});
    })""",
        parity,
    )
    assert result["type"] == "done", result
    if parity:
        return result
    a, b = zip(*result["samples"][1:])
    result.update(
        median_prefill_ms=statistics.median(a), median_tokens_s=statistics.median(b)
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path)
    p.add_argument(
        "--bench",
        type=Path,
        help="Benchmark this ONNX folder instead of testing the UI",
    )
    p.add_argument(
        "--parity",
        type=Path,
        help="Check a --bench export against the reference JSON from verify.py",
    )
    a = p.parse_args()
    if a.parity and not a.bench:
        p.error("--parity requires --bench")
    if a.evidence:
        a.evidence.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        if a.bench:
            subprocess.run(
                [
                    "node_modules/.bin/esbuild",
                    "test-worker.js",
                    "--bundle",
                    "--format=esm",
                    "--platform=browser",
                    "--minify",
                    "--outfile=" + tmp + "/test-worker.js",
                    "--conditions=onnxruntime-web-use-extern-wasm",
                ],
                check=True,
            )

        class Handler(Player):
            def do_GET(self):
                if self.path == "/empty":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                else:
                    super().do_GET()

            def translate_path(self, path):
                if a.bench:
                    if path in ("/decoder.json", "/model.onnx", "/tokenizer.json"):
                        return str(a.bench / path[1:])
                    if path == "/test-worker.js":
                        return tmp + path
                return super().translate_path(path)

        with http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(Handler, directory="dist")
        ) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            root = f"http://127.0.0.1:{server.server_port}/"
            browser = pw.chromium.launch(args=["--disable-gpu"])
            page = browser.new_page()
            try:
                if a.bench:
                    result = bench(page, root, bool(a.parity))
                    if a.parity:
                        expected = json.loads(a.parity.read_text())
                        assert result["ids"] == expected["ids"]
                        assert len(result["choices"]) == 512
                        matches = sum(
                            u == v
                            for u, v in zip(
                                result.pop("choices"), expected["choices"], strict=True
                            )
                        )
                        result["matching_choices"] = matches
                        assert matches >= 510, matches
                    result["browser"] = browser.version
                    result["model"] = json.loads(
                        (a.bench / "decoder.json").read_text()
                    )["sha256"]
                    print(json.dumps(result, indent=2))
                else:
                    smoke(page, root, a.evidence)
            finally:
                browser.close()
                server.shutdown()


if __name__ == "__main__":
    main()
