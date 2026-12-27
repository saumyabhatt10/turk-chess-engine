"""
Start the website on this laptop:

    .venv\\Scripts\\python.exe website.py

then open http://localhost:8000 (it opens by itself). Ctrl+C stops it.

What happens:
  1. If the web pages (web/) changed since the last build, they are
     rebuilt into web/dist/ with `npm run build` (needs Node.js).
  2. The Python server (server/app.py) starts. It runs Turk, the Elo
     model and saves your games, and serves the pages from web/dist/.

For working on the pages themselves, run `npm run dev` in web/ as well
and use http://localhost:5173 instead (it reloads on every edit).
"""

import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
WEB_DIR = PROJECT_DIR / "web"
DIST = WEB_DIR / "dist" / "index.html"
PORT = 8000


def newest_change(folder):
    return max(p.stat().st_mtime for p in folder.rglob("*") if p.is_file())


def build_if_needed():
    sources = [WEB_DIR / "src", WEB_DIR / "public", WEB_DIR / "index.html"]
    newest = max(newest_change(p) if p.is_dir() else p.stat().st_mtime for p in sources)
    if DIST.exists() and DIST.stat().st_mtime >= newest:
        return
    print("Building the website (web/ -> web/dist/)...")
    npm = "npm.cmd" if os.name == "nt" else "npm"
    if not (WEB_DIR / "node_modules").exists():
        subprocess.run([npm, "install"], cwd=WEB_DIR, check=True)
    subprocess.run([npm, "run", "build"], cwd=WEB_DIR, check=True)


def main():
    build_if_needed()
    import uvicorn

    port = PORT
    if "--port" in sys.argv:   # e.g. a second copy for testing: --port 8001
        port = int(sys.argv[sys.argv.index("--port") + 1])
    url = f"http://localhost:{port}"
    print(f"\nWebsite running at {url}  (Ctrl+C to stop)\n")
    if "--no-browser" not in sys.argv:
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    sys.path.insert(0, str(PROJECT_DIR))
    uvicorn.run("server.app:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
