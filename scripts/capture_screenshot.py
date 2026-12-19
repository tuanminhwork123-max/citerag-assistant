"""Capture a full-fidelity screenshot of the live CiteRAG Assistant workspace.

Starts uvicorn on 127.0.0.1:8103, waits for /api/health, renders /?demo=1 with
headless Chrome at 1440x920, saves docs/screenshots/dashboard.png, and cleanly
terminates the temporary server.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
SCREENSHOT_PATH = ROOT_DIR / "docs" / "screenshots" / "dashboard.png"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

HOST = "127.0.0.1"
PORT = 8103
BASE_URL = f"http://{HOST}:{PORT}"


def wait_for_health(timeout_seconds: float = 20.0) -> None:
    deadline = time.time() + timeout_seconds
    last_error: str = "no response"
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{BASE_URL}/api/health", timeout=2.0)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
            last_error = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(0.35)
    raise RuntimeError(f"Server at {BASE_URL} failed health check: {last_error}")


def main() -> None:
    if not CHROME_EXE.exists():
        raise FileNotFoundError(f"Chrome executable not found at: {CHROME_EXE}")

    SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SCREENSHOT_PATH.exists():
        SCREENSHOT_PATH.unlink()

    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_health()

        chrome_cmd = [
            str(CHROME_EXE),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--window-size=1440,920",
            "--virtual-time-budget=6000",
            f"--screenshot={SCREENSHOT_PATH}",
            f"{BASE_URL}/?demo=1",
        ]
        result = subprocess.run(
            chrome_cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=45,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Chrome screenshot failed (exit {result.returncode}): {result.stderr}"
            )

        if not SCREENSHOT_PATH.exists():
            raise RuntimeError(f"Expected screenshot not created: {SCREENSHOT_PATH}")

        size_bytes = SCREENSHOT_PATH.stat().st_size
        assert size_bytes > 30_000, f"Screenshot unexpectedly small ({size_bytes} bytes)"
        print(f"Captured dashboard screenshot: {SCREENSHOT_PATH} ({size_bytes:,} bytes)")
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
