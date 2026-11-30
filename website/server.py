"""
Simple local HTTP server to launch the SentimentLens web app.

Usage:
    python server.py
Then open your browser at:
    http://localhost:8000
"""

import http.server
import socketserver
import webbrowser
from pathlib import Path

PORT = 8000
DIRECTORY = Path(__file__).parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORY), **kwargs)


def main():
    print("=" * 60)
    print("      SentimentLens Web Application Server")
    print("=" * 60)
    print(f"Serving app from: {DIRECTORY.resolve()}")
    print(f"URL: http://localhost:{PORT}")
    print("Press Ctrl+C to stop the server.\n")

    webbrowser.open(f"http://localhost:{PORT}")

    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
