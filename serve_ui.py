"""Serve the interactive Microscopy Descriptor Lab on http://127.0.0.1:8000."""

from __future__ import annotations

import functools
import http.server
import os
import socketserver


def main() -> None:
    web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=web_dir)
    port = 8000
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Serving Microscopy Descriptor Lab (Hackathon 2.6) at http://127.0.0.1:{port}/")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
