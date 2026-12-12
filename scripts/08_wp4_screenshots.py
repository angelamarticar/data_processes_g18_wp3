"""WP4 screenshots: one PNG per Streamlit view/tab plus the Swagger page of the scoring API.

Starts the Streamlit app (on a temporary DuckDB rebuilt from the Gold Parquet files, so it works while
another Streamlit app holds data/wp4/wp4.duckdb) and the FastAPI service headless on free local ports, drives the installed
Google Chrome with Playwright and writes outputs/wp4_screenshots/{operations,seller,
monitoring_tracking,monitoring_report,api_docs}.png. Fails if any view renders an exception.

Run: uv run python scripts/08_wp4_screenshots.py   (needs scripts/07 first)
"""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from olist_wp3.config import PROJECT_ROOT
from olist_wp3.exploitation.data.store import load_duckdb
from olist_wp3.exploitation.logging_utils import configure_logging
from olist_wp3.exploitation.settings import SCREENSHOT_DIR

logger = logging.getLogger("wp4.screenshots")

APP_PATH = PROJECT_ROOT / "src" / "olist_wp3" / "exploitation" / "ui" / "app.py"
VIEWPORT = {"width": 1440, "height": 900}
STARTUP_TIMEOUT_S = 180
RENDER_TIMEOUT_MS = 120_000


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_http(url: str, timeout_s: float = STARTUP_TIMEOUT_S) -> None:
    """Block until `url` answers 200.

    Raises:
        TimeoutError: If it does not answer within `timeout_s`.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError), urllib.request.urlopen(url, timeout=2) as resp:
            if resp.status == 200:
                return
        time.sleep(0.5)
    raise TimeoutError(f"{url} did not answer within {timeout_s:.0f} s")


@contextlib.contextmanager
def _serve(cmd: list[str], health_url: str, name: str, env: dict[str, str] | None = None) -> Iterator[None]:
    """Run `cmd` in the background until the block exits, once `health_url` answers."""
    logger.info("Starting %s: %s", name, " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait_http(health_url)
        logger.info("%s ready at %s", name, health_url)
        yield
    finally:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        if proc.poll() is None:
            proc.kill()


def _settle_streamlit(page: Page) -> None:
    """Wait until the script run has finished and every chart has drawn.

    Raises:
        RuntimeError: If the page shows a Streamlit exception.
    """
    page.wait_for_selector('[data-testid="stMain"] h1', state="visible", timeout=RENDER_TIMEOUT_MS)
    page.wait_for_function(
        """() => !document.querySelector('[data-testid="stStatusWidget"]')
               && !document.querySelector('[data-testid="stSkeleton"]')""",
        timeout=RENDER_TIMEOUT_MS,
    )
    page.wait_for_function(
        """() => [...document.querySelectorAll('[data-testid="stVegaLiteChart"]')]
                 .filter(el => el.offsetParent !== null)
                 .every(el => el.querySelector('canvas, svg'))""",
        timeout=RENDER_TIMEOUT_MS,
    )
    page.wait_for_timeout(1500)
    errors = page.locator('[data-testid="stException"]')
    if errors.count():
        raise RuntimeError(f"{page.url} renders an exception: {errors.first.inner_text()[:500]}")


def _capture_streamlit(page: Page, path: Path) -> None:
    """Grow the viewport to the scrollable main area until its height is stable, so the PNG holds the whole view."""
    height = 0
    for _ in range(6):
        new_height = page.evaluate(
            """() => {
                const main = document.querySelector('[data-testid="stMain"]');
                const block = document.querySelector('[data-testid="stMainBlockContainer"]');
                return Math.ceil(block.getBoundingClientRect().bottom + main.scrollTop);
            }"""
        )
        if new_height <= height:
            break
        height = new_height
        page.set_viewport_size({"width": VIEWPORT["width"], "height": max(VIEWPORT["height"], height + 40)})
        page.wait_for_timeout(1500)
    page.screenshot(path=path)
    page.set_viewport_size(VIEWPORT)
    logger.info("Saved %s (%d px tall)", path, height)


def capture_streamlit_views(page: Page, base_url: str, out_dir: Path) -> None:
    """Capture Operations, Seller and both Monitoring tabs."""
    for slug, path in (("operations", ""), ("seller", "seller")):
        page.goto(f"{base_url}/{path}")
        _settle_streamlit(page)
        _capture_streamlit(page, out_dir / f"{slug}.png")

    page.goto(f"{base_url}/monitoring")
    _settle_streamlit(page)
    _capture_streamlit(page, out_dir / "monitoring_tracking.png")
    page.get_by_role("tab", name="Report (monthly)").click()
    _settle_streamlit(page)
    _capture_streamlit(page, out_dir / "monitoring_report.png")


def capture_swagger(page: Page, base_url: str, out_dir: Path) -> None:
    """Capture /docs with POST /score expanded."""
    page.goto(f"{base_url}/docs")
    page.wait_for_selector(".opblock-post", timeout=RENDER_TIMEOUT_MS)
    page.locator(".opblock-post .opblock-summary").first.click()
    page.wait_for_selector(".opblock-post .opblock-body", timeout=RENDER_TIMEOUT_MS)
    page.wait_for_timeout(1000)
    page.screenshot(path=out_dir / "api_docs.png", full_page=True)
    logger.info("Saved %s", out_dir / "api_docs.png")


def _private_duckdb(tmp_dir: Path) -> dict[str, str]:
    """Environment pointing the app at a fresh DuckDB built from the Gold Parquet files in `tmp_dir`."""
    path = tmp_dir / "wp4.duckdb"
    load_duckdb(path)
    return {**os.environ, "WP4_DUCKDB_PATH": str(path)}


def main() -> int:
    """Start both services, capture every view; return the process exit code."""
    configure_logging()
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    ui_port, api_port = _free_port(), _free_port()
    ui_url, api_url = f"http://127.0.0.1:{ui_port}", f"http://127.0.0.1:{api_port}"
    streamlit_cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP_PATH),
        "--server.headless", "true", "--server.port", str(ui_port),
    ]
    api_cmd = [sys.executable, "-m", "uvicorn", "olist_wp3.scalability.serving:app", "--port", str(api_port)]

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
        _serve(streamlit_cmd, f"{ui_url}/_stcore/health", "Streamlit", env=_private_duckdb(Path(tmp))),
        _serve(api_cmd, f"{api_url}/health", "FastAPI"),
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(channel="chrome")
        try:
            page = browser.new_page(viewport=VIEWPORT, locale="en-US", timezone_id="America/Sao_Paulo")
            capture_streamlit_views(page, ui_url, SCREENSHOT_DIR)
            capture_swagger(page, api_url, SCREENSHOT_DIR)
        finally:
            browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
