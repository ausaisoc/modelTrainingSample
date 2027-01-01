"""Serve the local player to this computer only. Close the terminal to stop."""

import http.server
import threading
import webbrowser
from functools import partial
from pathlib import Path
from typing import ClassVar


class Player(http.server.SimpleHTTPRequestHandler):
    extensions_map: ClassVar = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".onnx": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        super().end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if not (root / "model.onnx").is_file() and (root / "dist").is_dir():
        root = root / "dist"
    if not (root / "model.onnx").is_file():
        raise SystemExit("Build the player before launching it.")
    with http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(Player, directory=str(root))
    ) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("EscarpmentLLM V1.1", url, "\nPress Control-C to stop.", flush=True)
        threading.Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
