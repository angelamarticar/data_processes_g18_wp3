"""Concurrent HTTP load generator against a uvicorn subprocess running the scoring service.

The generator runs on the same machine as the server, so client and server share the CPU cores;
results are an upper bound on latency for this hardware rather than a production figure.
"""

from __future__ import annotations

import http.client
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import httpx
import numpy as np
import psutil

from olist_wp3.config import PROJECT_ROOT

APP_PATH = "olist_wp3.scalability.serving:app"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


class UvicornServer:
    """Start uvicorn in a child process, wait for /health, and kill the whole process tree on exit."""

    def __init__(self, workers: int = 1, startup_timeout_s: float = 180.0) -> None:
        self.workers = workers
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "UvicornServer":
        cmd = [sys.executable, "-m", "uvicorn", APP_PATH, "--host", "127.0.0.1", "--port", str(self.port),
               "--workers", str(self.workers), "--log-level", "warning", "--no-access-log"]
        self.proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
        t_launch = time.time()
        deadline = t_launch + self.startup_timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"uvicorn exited early with code {self.proc.returncode}")
            try:
                r = httpx.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("orders", 0) > 0:
                    # Workers only accept connections once their startup (model + feature store load)
                    # has finished. They all start together, so after the first one answers we wait
                    # as long again to let the others finish before measuring.
                    if self.workers > 1:
                        time.sleep(max(2.0, time.time() - t_launch))
                    self.startup_seconds = round(time.time() - t_launch, 1)
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.__exit__(None, None, None)
        raise TimeoutError(f"uvicorn did not become healthy within {self.startup_timeout_s:.0f}s")

    def __exit__(self, *exc) -> None:
        if self.proc is None:
            return
        try:
            parent = psutil.Process(self.proc.pid)
            procs = parent.children(recursive=True) + [parent]
            for p in procs:
                p.kill()
            psutil.wait_procs(procs, timeout=10)
        except psutil.NoSuchProcess:
            pass
        self.proc = None


def _client_process(port: int, endpoint: str, order_ids: list[str], n_threads: int, n_requests: int, n_warmup: int, offset: int) -> tuple[list[float], float, float, int]:
    """
    One load-generator process: `n_threads` threads, each with its own keep-alive connection, share
    `n_requests` POSTs. Returns latencies (ms), wall-clock start/end and the error count.
    A short GIL switch interval keeps the client from adding its own multi-ms scheduling delays.
    """
    sys.setswitchinterval(1e-4)
    lock = threading.Lock()
    counter = iter(range(n_requests))
    latencies = [0.0] * n_requests
    errors = [0]
    start_gate = threading.Barrier(n_threads + 1)

    def worker() -> None:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        for k in range(n_warmup):
            conn.request("POST", f"/{endpoint}/{order_ids[(offset + k) % len(order_ids)]}")
            conn.getresponse().read()
        start_gate.wait()
        while True:
            with lock:
                k = next(counter, None)
            if k is None:
                break
            path = f"/{endpoint}/{order_ids[(offset + k) % len(order_ids)]}"
            t0 = time.perf_counter()
            try:
                conn.request("POST", path)
                resp = conn.getresponse()
                resp.read()
                if resp.status != 200:
                    errors[0] += 1
            except (OSError, http.client.HTTPException):
                errors[0] += 1
                conn.close()
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            latencies[k] = (time.perf_counter() - t0) * 1000.0
        conn.close()

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    start_gate.wait()
    t_start = time.time()
    for t in threads:
        t.join()
    return latencies, t_start, time.time(), errors[0]


def _run_level(port: int, endpoint: str, order_ids: list[str], concurrency: int, n_requests: int, n_warmup: int, max_procs: int = 4) -> dict:
    """`concurrency` simultaneous keep-alive clients spread over up to `max_procs` client processes."""
    n_procs = min(concurrency, max_procs)
    threads = [concurrency // n_procs + (1 if i < concurrency % n_procs else 0) for i in range(n_procs)]
    reqs = [round(n_requests * t / concurrency) for t in threads]
    with ProcessPoolExecutor(max_workers=n_procs) as ex:
        futs = [ex.submit(_client_process, port, endpoint, order_ids, threads[i], reqs[i], n_warmup, i * 7919)
                for i in range(n_procs)]
        parts = [f.result() for f in futs]

    latencies = np.concatenate([np.asarray(p[0]) for p in parts])
    wall = max(p[2] for p in parts) - min(p[1] for p in parts)
    return {
        "concurrency": concurrency,
        "client_processes": n_procs,
        "n_requests": int(latencies.size),
        "errors": int(sum(p[3] for p in parts)),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "max_ms": round(float(latencies.max()), 3),
        "throughput_rps": round(latencies.size / wall, 1),
    }


def run_load_test(
    workers: int,
    endpoints: dict[str, int],
    concurrency_levels: list[int],
    order_ids: list[str],
    n_warmup: int = 3,
) -> dict:
    """Start one server, then sweep concurrency for each endpoint; `endpoints` maps name -> requests per level."""
    results: dict = {"workers": workers, "endpoints": {}}
    with UvicornServer(workers=workers) as srv:
        port = srv.port
        results["startup_seconds"] = srv.startup_seconds
        for endpoint, n_req in endpoints.items():
            rows = []
            for c in concurrency_levels:
                row = _run_level(port, endpoint, order_ids, c, n_req, n_warmup)
                rows.append(row)
                print(f"    workers={workers} /{endpoint:<14} c={c:>3}: p50={row['p50_ms']:8.2f} ms  p95={row['p95_ms']:8.2f} ms  "
                      f"{row['throughput_rps']:8.1f} req/s  errors={row['errors']}", flush=True)
            results["endpoints"][endpoint] = rows
    time.sleep(1.0)
    results["port_released"] = not _port_in_use(port)
    return results
