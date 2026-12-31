#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Official Registered Proxy (`starter_rr_proxy`): N-replica Round-Robin HTTP proxy.

Fixes two silent SLA killers observed on 96-concurrency multi-die runs:
  1. `ThreadingHTTPServer.request_queue_size = 1024` (eliminates default backlog=5 SYN drops).
  2. Non-blocking per-chunk SSE forwarding via `resp.read1(4096)` + immediate flush
     (eliminates `resp.read(8192)` buffering stalls on streaming first-token delivery).
  3. `/reset_prefix_cache` fanout always sends JSON `{}` with `Content-Type: application/json`
     and returns an explicit per-backend HTTP status summary (non-200 surfaces as 502 error).
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import math
import multiprocessing
import os
import signal
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit

_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
})

DEFAULT_REQUEST_QUEUE_SIZE = 1024
DEFAULT_STREAM_CHUNK_BYTES = 4096
DEFAULT_TTFT_WINDOW_SIZE = 256
DEFAULT_QUEUE_TIMEOUT_S = 30.0
DEFAULT_ROUTER_STRATEGY = "rr"
VALID_ROUTER_STRATEGIES = ("rr", "lane_affinity_rr")
DEFAULT_LONG_CHARS = 30000
DEFAULT_LONG_PER_DIE = 8
DEFAULT_PREFIX_COALESCE_MS = 0.0
DEFAULT_COALESCE_MIN_CHARS = 1000
DEFAULT_SHORT_AFFINITY_MAX_INFLIGHT = 6
MAX_PREFIX_MAP_ENTRIES = 20000
MAX_WARMING_ENTRIES = 4096
_FAST_MM_PARSE_THRESHOLD_BYTES = 262144
_FAST_MM_SLICE = (4096, 12288)


def extract_prefix_key_and_weight(body: bytes) -> tuple[str, int]:
    """Extract (prefix_hash, approx_chars) without expensive full JSON parse on multi-MB multimodal bodies."""
    if not body:
        return "", 0
    if len(body) > _FAST_MM_PARSE_THRESHOLD_BYTES:
        lo, hi = _FAST_MM_SLICE
        return hashlib.sha1(body[lo:hi]).hexdigest(), 1_000_000
    try:
        payload = json.loads(body)
    except Exception:
        return "", 0
    if not isinstance(payload, dict):
        return "", 0
    text_parts: list[str] = []
    full_len = 0
    imgs = 0
    if "messages" in payload and isinstance(payload["messages"], list):
        for msg in payload["messages"]:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                full_len += len(content)
                text_parts.append(content[:512])
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "text":
                        t = str(part.get("text", ""))
                        full_len += len(t)
                        text_parts.append(t[:512])
                    elif ptype == "image_url":
                        imgs += 1
                        url_obj = part.get("image_url")
                        if isinstance(url_obj, dict):
                            text_parts.append(str(url_obj.get("url", ""))[:256])
    else:
        prompt = str(payload.get("prompt", ""))
        full_len += len(prompt)
        if prompt:
            text_parts.append(prompt[:1024])
    text = "".join(text_parts)
    key = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest() if text else ""
    return key, full_len + imgs * 4000


def supports_reuse_port() -> bool:
    """Return True if the platform socket module exposes SO_REUSEPORT."""
    return hasattr(socket, "SO_REUSEPORT")


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return round(ordered[0], 3)
    idx = (n - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 3)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


class _BackendState:
    """Per-backend runtime telemetry and optional concurrency admission semaphore."""

    def __init__(
        self,
        url: str,
        *,
        max_inflight: int = 0,
        ttft_window_size: int = DEFAULT_TTFT_WINDOW_SIZE,
    ) -> None:
        self.url = url
        self.max_inflight = max(0, int(max_inflight))
        self.semaphore = threading.BoundedSemaphore(self.max_inflight) if self.max_inflight > 0 else None
        self.lock = threading.Lock()
        self.inflight = 0
        self.long_inflight = 0
        self.weighted_inflight = 0
        self.completed = 0
        self.errors = 0
        self.rejected = 0
        self.recent_ttft_ms: collections.deque[float] = collections.deque(maxlen=max(16, int(ttft_window_size)))

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            samples = list(self.recent_ttft_ms)
            return {
                "url": self.url,
                "inflight": self.inflight,
                "long_inflight": self.long_inflight,
                "weighted_inflight": self.weighted_inflight,
                "completed": self.completed,
                "errors": self.errors,
                "rejected": self.rejected,
                "recent_ttft_samples": len(samples),
                "recent_ttft_p50_ms": _percentile(samples, 0.50),
                "recent_ttft_p95_ms": _percentile(samples, 0.95),
            }


def parse_backends(
    backends_csv: str,
    base_port: int,
    num_backends: int,
) -> list[tuple[str, int, str]]:
    """Parse comma-separated backend URLs or generate localhost sequential ports."""
    if backends_csv.strip():
        urls = [u.strip().rstrip("/") for u in backends_csv.split(",") if u.strip()]
    else:
        urls = [f"http://127.0.0.1:{base_port + i}" for i in range(num_backends)]
    out: list[tuple[str, int, str]] = []
    for u in urls:
        parsed = urlsplit(u if "://" in u else f"http://{u}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        out.append((host, port, f"http://{host}:{port}"))
    if not out:
        raise ValueError("At least one backend must be configured")
    return out


def probe_backend(
    host: str,
    port: int,
    method: str,
    path: str,
    timeout: float,
    *,
    json_body: bytes | None = None,
) -> dict[str, Any]:
    """Send a control-plane request (e.g. /health or /reset_prefix_cache) to one backend."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers: dict[str, str] = {"Connection": "close"}
        body = json_body
        if method.upper() == "POST":
            if body is None:
                body = b"{}"
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw_body = resp.read(1024).decode("utf-8", errors="replace")
        body_ok = True
        if resp.status == 200 and raw_body.strip():
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict):
                    if "ok" in parsed and not bool(parsed["ok"]):
                        body_ok = False
                    if "failed" in parsed:
                        fv = parsed["failed"]
                        if (isinstance(fv, int) and fv > 0) or (isinstance(fv, list) and len(fv) > 0):
                            body_ok = False
            except Exception:
                pass
        ok = (resp.status == 200) and body_ok
        rec: dict[str, Any] = {
            "backend": f"http://{host}:{port}",
            "status": resp.status,
            "ok": ok,
            "body": raw_body,
        }
        if not ok:
            rec["error"] = f"http_{resp.status}" if resp.status != 200 else "backend_reported_failure"
        return rec
    except Exception as exc:
        return {
            "backend": f"http://{host}:{port}",
            "status": 502,
            "ok": False,
            "error": str(exc),
        }
    finally:
        conn.close()


def _read_stream_chunk(resp: http.client.HTTPResponse, max_bytes: int = DEFAULT_STREAM_CHUNK_BYTES) -> bytes:
    """Read one immediately available chunk without blocking to fill the full buffer."""
    read1 = getattr(resp, "read1", None)
    if callable(read1):
        return read1(max_bytes)
    return resp.read(max_bytes)


class RRProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = DEFAULT_REQUEST_QUEUE_SIZE

    def __init__(
        self,
        addr: tuple[str, int],
        backends: list[tuple[str, int, str]],
        timeout: float,
        *,
        backlog: int = DEFAULT_REQUEST_QUEUE_SIZE,
        max_inflight_per_backend: int = 0,
        queue_timeout_s: float = DEFAULT_QUEUE_TIMEOUT_S,
        reuse_port: bool = False,
        ttft_window_size: int = DEFAULT_TTFT_WINDOW_SIZE,
        router_strategy: str = DEFAULT_ROUTER_STRATEGY,
        long_chars: int = DEFAULT_LONG_CHARS,
        long_per_die: int = DEFAULT_LONG_PER_DIE,
        prefix_coalesce_ms: float = DEFAULT_PREFIX_COALESCE_MS,
        coalesce_min_chars: int = DEFAULT_COALESCE_MIN_CHARS,
        short_affinity_max_inflight: int = DEFAULT_SHORT_AFFINITY_MAX_INFLIGHT,
    ) -> None:
        if router_strategy not in VALID_ROUTER_STRATEGIES:
            raise ValueError(f"Unsupported router_strategy={router_strategy!r}; choose from {VALID_ROUTER_STRATEGIES}")
        self.request_queue_size = max(128, int(backlog))
        self.reuse_port = bool(reuse_port)
        self.max_inflight_per_backend = max(0, int(max_inflight_per_backend))
        self.queue_timeout_s = max(0.0, float(queue_timeout_s))
        self.router_strategy = router_strategy
        self.long_chars = max(1, int(long_chars))
        self.long_per_die = max(1, int(long_per_die))
        self.prefix_coalesce_s = max(0.0, float(prefix_coalesce_ms)) / 1000.0
        self.coalesce_min_chars = max(1, int(coalesce_min_chars))
        self.short_affinity_max_inflight = max(1, int(short_affinity_max_inflight))
        self.started_monotonic = time.monotonic()
        super().__init__(addr, RRProxyHandler)
        self.backends = backends
        self._backend_by_url: dict[str, tuple[str, int, str]] = {url: (h, p, url) for h, p, url in backends}
        self.timeout = timeout
        self._lock = threading.Lock()
        self._rr = itertools.cycle(backends)
        self._short_rr_counter = 0
        self._prefix_map: dict[str, str] = {}
        self._warming: dict[str, tuple[str, threading.Event, float]] = {}
        self._router_stats: dict[str, int] = {
            "affinity_hits": 0,
            "long_requests": 0,
            "short_requests": 0,
            "lane_dirty_fallbacks": 0,
            "long_overflows": 0,
            "coalesced_waits": 0,
            "short_affinity_hits": 0,
            "leader_wakeups": 0,
        }
        self._stats_lock = threading.Lock()
        self._total_requests = 0
        self._total_errors = 0
        self._backend_states: dict[str, _BackendState] = {
            url: _BackendState(
                url,
                max_inflight=self.max_inflight_per_backend,
                ttft_window_size=ttft_window_size,
            )
            for _, _, url in backends
        }

    def server_bind(self) -> None:
        if self.reuse_port and supports_reuse_port():
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        super().server_bind()

    def next_backend(self) -> tuple[str, int, str]:
        with self._lock:
            return next(self._rr)

    def clear_prefix_affinity(self) -> None:
        with self._lock:
            for _, ev, _ in self._warming.values():
                ev.set()
            self._warming.clear()
            self._prefix_map.clear()

    def record_leader_wakeup(self) -> None:
        with self._lock:
            self._router_stats["leader_wakeups"] += 1

    def select_and_reserve_backend(self, body: bytes) -> tuple[tuple[str, int, str], bool, int]:
        """Select a backend according to router_strategy and reserve weighted/long inflight atomically."""
        be, is_long, weight, _, _, _ = self.select_and_reserve_with_coalesce(body)
        return be, is_long, weight

    def select_and_reserve_with_coalesce(
        self,
        body: bytes,
    ) -> tuple[tuple[str, int, str], bool, int, threading.Event | None, float, threading.Event | None]:
        """Select backend with optional event-driven prefix flight coalescing and warmed-prefix retention.

        Returns `(backend_tuple, is_long, weight, wait_event, wait_timeout_s, leader_event)`.
        """
        if self.router_strategy == "rr":
            with self._lock:
                be = next(self._rr)
                st = self._backend_states[be[2]]
                with st.lock:
                    st.weighted_inflight += 1
            return be, False, 1, None, 0.0, None

        key, chars = extract_prefix_key_and_weight(body)
        weight = max(1, chars // 2)
        is_long = chars >= self.long_chars
        wait_event: threading.Event | None = None
        wait_timeout_s = 0.0
        leader_event: threading.Event | None = None
        with self._lock:
            bound_url = self._prefix_map.get(key) if key else None
            chosen_url: str
            if is_long:
                if (
                    bound_url
                    and bound_url in self._backend_states
                    and self._backend_states[bound_url].long_inflight < self.long_per_die
                ):
                    self._router_stats["affinity_hits"] += 1
                    chosen_url = bound_url
                else:
                    cands = [
                        url for _, _, url in self.backends
                        if self._backend_states[url].long_inflight < self.long_per_die
                    ]
                    if not cands:
                        self._router_stats["long_overflows"] += 1
                        cands = [url for _, _, url in self.backends]
                    clean = [u for u in cands if self._backend_states[u].long_inflight == 0]
                    pool = clean or cands
                    chosen_url = min(
                        pool,
                        key=lambda u: (
                            self._backend_states[u].long_inflight,
                            self._backend_states[u].weighted_inflight,
                        ),
                    )
                    self._router_stats["long_requests"] += 1
                if key:
                    if len(self._prefix_map) >= MAX_PREFIX_MAP_ENTRIES:
                        self._prefix_map.clear()
                    self._prefix_map[key] = chosen_url
            else:
                clean = [url for _, _, url in self.backends if self._backend_states[url].long_inflight == 0]
                pool = clean or [url for _, _, url in self.backends]
                if not clean:
                    self._router_stats["lane_dirty_fallbacks"] += 1
                now = time.monotonic()
                if self.prefix_coalesce_s > 0.0 and key and chars >= self.coalesce_min_chars:
                    warm = self._warming.get(key)
                    if warm is not None and not warm[1].is_set() and warm[2] > now and warm[0] in pool:
                        chosen_url = warm[0]
                        wait_event = warm[1]
                        wait_timeout_s = max(0.0, warm[2] - now)
                        self._router_stats["coalesced_waits"] += 1
                    elif (
                        bound_url
                        and bound_url in pool
                        and self._backend_states[bound_url].inflight < self.short_affinity_max_inflight
                        and (warm is None or warm[1].is_set() or warm[2] <= now)
                    ):
                        chosen_url = bound_url
                        self._router_stats["short_affinity_hits"] += 1
                    else:
                        idx = self._short_rr_counter % len(pool)
                        self._short_rr_counter += 1
                        chosen_url = pool[idx]
                        ev = threading.Event()
                        if len(self._warming) >= MAX_WARMING_ENTRIES:
                            for _, old_ev, _ in self._warming.values():
                                old_ev.set()
                            self._warming.clear()
                        self._warming[key] = (chosen_url, ev, now + self.prefix_coalesce_s)
                        if len(self._prefix_map) >= MAX_PREFIX_MAP_ENTRIES:
                            self._prefix_map.clear()
                        self._prefix_map[key] = chosen_url
                        leader_event = ev
                else:
                    idx = self._short_rr_counter % len(pool)
                    self._short_rr_counter += 1
                    chosen_url = pool[idx]
                self._router_stats["short_requests"] += 1

            st = self._backend_states[chosen_url]
            with st.lock:
                st.weighted_inflight += weight
                if is_long:
                    st.long_inflight += 1
            return self._backend_by_url[chosen_url], is_long, weight, wait_event, wait_timeout_s, leader_event

    def release_backend_weight(self, url: str, *, is_long: bool, weight: int) -> None:
        st = self._backend_states[url]
        with self._lock:
            with st.lock:
                st.weighted_inflight = max(0, st.weighted_inflight - weight)
                if is_long:
                    st.long_inflight = max(0, st.long_inflight - 1)

    def get_backend_state(self, url: str) -> _BackendState:
        return self._backend_states[url]

    def record_request_start(self) -> None:
        with self._stats_lock:
            self._total_requests += 1

    def record_request_error(self) -> None:
        with self._stats_lock:
            self._total_errors += 1

    def metrics_snapshot(self) -> dict[str, Any]:
        uptime_s = max(1e-6, time.monotonic() - self.started_monotonic)
        with self._stats_lock:
            total_reqs = self._total_requests
            total_errs = self._total_errors
        with self._lock:
            router_stats = dict(self._router_stats)
            router_stats["tracked_prefix_keys"] = len(self._prefix_map)
        return {
            "ok": True,
            "pid": os.getpid(),
            "uptime_s": round(uptime_s, 3),
            "router_strategy": self.router_strategy,
            "long_chars": self.long_chars,
            "long_per_die": self.long_per_die,
            "prefix_coalesce_ms": round(self.prefix_coalesce_s * 1000.0, 2),
            "coalesce_min_chars": self.coalesce_min_chars,
            "short_affinity_max_inflight": self.short_affinity_max_inflight,
            "router_stats": router_stats,
            "total_requests": total_reqs,
            "total_errors": total_errs,
            "req_per_s": round(total_reqs / uptime_s, 3),
            "max_inflight_per_backend": self.max_inflight_per_backend,
            "queue_timeout_s": self.queue_timeout_s,
            "backends": [self._backend_states[url].snapshot() for _, _, url in self.backends],
        }

    def fanout(self, method: str, path: str, *, json_body: bytes | None = None) -> list[dict[str, Any]]:
        with ThreadPoolExecutor(max_workers=max(1, len(self.backends))) as pool:
            futs = [
                pool.submit(probe_backend, h, p, method, path, self.timeout, json_body=json_body)
                for h, p, _ in self.backends
            ]
            return [f.result() for f in futs]


class RRProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _drain_request_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length > 0 else b""

    def _forward(self, method: str) -> None:
        srv: RRProxyServer = self.server  # type: ignore[assignment]
        body = self._drain_request_body()
        (host, port, url), is_long, weight, wait_event, wait_timeout_s, leader_event = (
            srv.select_and_reserve_with_coalesce(body)
        )
        if wait_event is not None and wait_timeout_s > 0.0:
            wait_event.wait(timeout=wait_timeout_s)
        state = srv.get_backend_state(url)
        srv.record_request_start()
        t_start = time.perf_counter()

        acquired = False
        if state.semaphore is not None:
            if srv.queue_timeout_s > 0:
                acquired = state.semaphore.acquire(timeout=srv.queue_timeout_s)
            else:
                acquired = state.semaphore.acquire(blocking=False)
            if not acquired:
                if leader_event is not None and not leader_event.is_set():
                    leader_event.set()
                srv.release_backend_weight(url, is_long=is_long, weight=weight)
                with state.lock:
                    state.errors += 1
                    state.rejected += 1
                srv.record_request_error()
                self._send_json(
                    503,
                    {
                        "error": "backend max_inflight queue timeout",
                        "backend": url,
                        "max_inflight_per_backend": state.max_inflight,
                        "queue_timeout_s": srv.queue_timeout_s,
                    },
                )
                return

        with state.lock:
            state.inflight += 1

        fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
        if body:
            fwd_headers["Content-Length"] = str(len(body))
        fwd_headers["Connection"] = "close"

        conn = http.client.HTTPConnection(host, port, timeout=srv.timeout)
        headers_sent = False
        had_error = False
        ttft_recorded = False
        try:
            conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
            if resp.status >= 500:
                had_error = True
            self.send_response(resp.status)
            is_chunked = False
            for k, v in resp.getheaders():
                if k.lower() in _HOP_BY_HOP:
                    continue
                self.send_header(k, v)
            if resp.getheader("Content-Length") is None:
                self.send_header("Transfer-Encoding", "chunked")
                is_chunked = True
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()
            headers_sent = True

            while True:
                chunk = _read_stream_chunk(resp, DEFAULT_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                if not ttft_recorded:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    with state.lock:
                        state.recent_ttft_ms.append(ttft_ms)
                    ttft_recorded = True
                    if leader_event is not None and not leader_event.is_set():
                        leader_event.set()
                        srv.record_leader_wakeup()
                if is_chunked:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if not ttft_recorded:
                ttft_ms = (time.perf_counter() - t_start) * 1000.0
                with state.lock:
                    state.recent_ttft_ms.append(ttft_ms)
                ttft_recorded = True
            if is_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except Exception as exc:
            had_error = True
            if not headers_sent:
                self._send_json(502, {"error": f"upstream {host}:{port} failed: {exc}"})
        finally:
            if leader_event is not None and not leader_event.is_set():
                leader_event.set()
            conn.close()
            srv.release_backend_weight(url, is_long=is_long, weight=weight)
            with state.lock:
                state.inflight = max(0, state.inflight - 1)
                if had_error:
                    state.errors += 1
                else:
                    state.completed += 1
            if had_error:
                srv.record_request_error()
            if acquired and state.semaphore is not None:
                state.semaphore.release()

    def do_GET(self) -> None:
        srv: RRProxyServer = self.server  # type: ignore[assignment]
        route = self.path.split("?")[0]
        if route == "/metrics_lite":
            self._send_json(200, srv.metrics_snapshot())
            return
        if route == "/health":
            results = srv.fanout("GET", "/health")
            ok_all = all(r["ok"] for r in results)
            failed = sum(1 for r in results if not r["ok"])
            self._send_json(
                200 if ok_all else 503,
                {"ok": ok_all, "healthy": len(results) - failed, "failed": failed, "total": len(results), "backends": results},
            )
            return
        self._forward("GET")

    def do_POST(self) -> None:
        srv: RRProxyServer = self.server  # type: ignore[assignment]
        if self.path.split("?")[0] == "/reset_prefix_cache":
            _ = self._drain_request_body()
            srv.clear_prefix_affinity()
            results = srv.fanout("POST", "/reset_prefix_cache", json_body=b"{}")
            ok_all = all(r["ok"] for r in results)
            failed = sum(1 for r in results if not r["ok"])
            self._send_json(
                200 if ok_all else 502,
                {
                    "ok": ok_all,
                    "reset_count": len(results) - failed,
                    "failed": failed,
                    "total": len(results),
                    "backends": results,
                },
            )
            return
        self._forward("POST")


def _worker_entry(
    host: str,
    port: int,
    backends: list[tuple[str, int, str]],
    timeout: float,
    backlog: int,
    max_inflight_per_backend: int,
    queue_timeout_s: float,
    reuse_port: bool,
    router_strategy: str = DEFAULT_ROUTER_STRATEGY,
    long_chars: int = DEFAULT_LONG_CHARS,
    long_per_die: int = DEFAULT_LONG_PER_DIE,
    prefix_coalesce_ms: float = DEFAULT_PREFIX_COALESCE_MS,
    coalesce_min_chars: int = DEFAULT_COALESCE_MIN_CHARS,
    short_affinity_max_inflight: int = DEFAULT_SHORT_AFFINITY_MAX_INFLIGHT,
) -> None:
    srv = RRProxyServer(
        (host, port),
        backends,
        timeout=timeout,
        backlog=backlog,
        max_inflight_per_backend=max_inflight_per_backend,
        queue_timeout_s=queue_timeout_s,
        reuse_port=reuse_port,
        router_strategy=router_strategy,
        long_chars=long_chars,
        long_per_die=long_per_die,
        prefix_coalesce_ms=prefix_coalesce_ms,
        coalesce_min_chars=coalesce_min_chars,
        short_affinity_max_inflight=short_affinity_max_inflight,
    )

    def _handle_stop(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    try:
        srv.serve_forever(poll_interval=0.2)
    finally:
        srv.server_close()


class MultiWorkerProxyManager:
    """Manage N SO_REUSEPORT proxy worker processes with clean signal teardown."""

    def __init__(
        self,
        host: str,
        port: int,
        backends: list[tuple[str, int, str]],
        *,
        workers: int = 2,
        timeout: float = 600.0,
        backlog: int = DEFAULT_REQUEST_QUEUE_SIZE,
        max_inflight_per_backend: int = 0,
        queue_timeout_s: float = DEFAULT_QUEUE_TIMEOUT_S,
        router_strategy: str = DEFAULT_ROUTER_STRATEGY,
        long_chars: int = DEFAULT_LONG_CHARS,
        long_per_die: int = DEFAULT_LONG_PER_DIE,
        prefix_coalesce_ms: float = DEFAULT_PREFIX_COALESCE_MS,
        coalesce_min_chars: int = DEFAULT_COALESCE_MIN_CHARS,
        short_affinity_max_inflight: int = DEFAULT_SHORT_AFFINITY_MAX_INFLIGHT,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.backends = backends
        self.workers = max(1, int(workers))
        self.timeout = float(timeout)
        self.backlog = int(backlog)
        self.max_inflight_per_backend = max(0, int(max_inflight_per_backend))
        self.queue_timeout_s = max(0.0, float(queue_timeout_s))
        self.router_strategy = router_strategy
        self.long_chars = max(1, int(long_chars))
        self.long_per_die = max(1, int(long_per_die))
        self.prefix_coalesce_ms = max(0.0, float(prefix_coalesce_ms))
        self.coalesce_min_chars = max(1, int(coalesce_min_chars))
        self.short_affinity_max_inflight = max(1, int(short_affinity_max_inflight))
        self.processes: list[multiprocessing.process.BaseProcess] = []

    def start(self) -> list[int]:
        if self.workers > 1 and not supports_reuse_port():
            raise RuntimeError("SO_REUSEPORT is not supported on this platform")
        ctx = multiprocessing.get_context("spawn")
        self.processes = []
        for idx in range(self.workers):
            proc = ctx.Process(
                target=_worker_entry,
                name=f"starter-rr-proxy-{idx}",
                args=(
                    self.host,
                    self.port,
                    self.backends,
                    self.timeout,
                    self.backlog,
                    self.max_inflight_per_backend,
                    self.queue_timeout_s,
                    self.workers > 1,
                    self.router_strategy,
                    self.long_chars,
                    self.long_per_die,
                    self.prefix_coalesce_ms,
                    self.coalesce_min_chars,
                    self.short_affinity_max_inflight,
                ),
            )
            proc.start()
            self.processes.append(proc)
        return [int(p.pid) for p in self.processes if p.pid is not None]

    def stop(self, timeout_s: float = 5.0) -> None:
        for proc in self.processes:
            if proc.is_alive():
                proc.terminate()
        deadline = time.monotonic() + max(0.5, timeout_s)
        for proc in self.processes:
            rem = max(0.05, deadline - time.monotonic())
            proc.join(timeout=rem)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)


def _main_impl(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Generic N-replica Round-Robin proxy with non-blocking SSE, /metrics_lite, admission control & SO_REUSEPORT workers."
    )
    p.add_argument("--host", default="0.0.0.0", help="Listen host (default 0.0.0.0)")
    p.add_argument("--port", type=int, default=18000, help="Listen port (default 18000)")
    p.add_argument("--backends", default="", help="Comma-separated backend URLs (overrides --backend-base-port)")
    p.add_argument("--backend-base-port", type=int, default=18100, help="First backend port on 127.0.0.1 (default 18100)")
    p.add_argument("--num-backends", type=int, default=8, help="Number of backends when using --backend-base-port (default 8)")
    p.add_argument("--backlog", type=int, default=DEFAULT_REQUEST_QUEUE_SIZE, help="TCP listen backlog (min 128, default 1024)")
    p.add_argument("--timeout", type=float, default=600.0, help="Per-request backend timeout seconds (default 600)")
    p.add_argument("--max-inflight-per-backend", type=int, default=0, help="Opt-in max concurrent requests per backend (0=disabled)")
    p.add_argument("--queue-timeout-s", type=float, default=DEFAULT_QUEUE_TIMEOUT_S, help="Max wait seconds for admission semaphore (default 30)")
    p.add_argument("--workers", type=int, default=1, help="Opt-in SO_REUSEPORT worker process count (default 1)")
    p.add_argument(
        "--router-strategy",
        choices=VALID_ROUTER_STRATEGIES,
        default=DEFAULT_ROUTER_STRATEGY,
        help="Routing strategy: rr (default) or opt-in lane_affinity_rr (long-prefix affinity concentration + clean short-lane RR)",
    )
    p.add_argument("--long-chars", type=int, default=DEFAULT_LONG_CHARS, help="Char threshold classifying a request as long under lane_affinity_rr (default 30000)")
    p.add_argument("--long-per-die", type=int, default=DEFAULT_LONG_PER_DIE, help="Max concurrent long requests per replica before spilling (default 8)")
    p.add_argument(
        "--prefix-coalesce-ms",
        type=float,
        default=DEFAULT_PREFIX_COALESCE_MS,
        help="Opt-in event-driven leader-first-byte prefix coalescing cap in ms under lane_affinity_rr (0=disabled; recommended 550)",
    )
    p.add_argument(
        "--coalesce-min-chars",
        type=int,
        default=DEFAULT_COALESCE_MIN_CHARS,
        help="Minimum prompt char length eligible for prefix coalescing & warmed-prefix sticky retention (default 1000)",
    )
    p.add_argument(
        "--short-affinity-max-inflight",
        type=int,
        default=DEFAULT_SHORT_AFFINITY_MAX_INFLIGHT,
        help="Max inflight requests on a warmed short/medium prefix replica before spilling to RR (default 6)",
    )
    args = p.parse_args(argv)
    backends = parse_backends(args.backends, args.backend_base_port, args.num_backends)

    workers = max(1, int(args.workers))
    if workers > 1 and supports_reuse_port():
        mgr = MultiWorkerProxyManager(
            args.host,
            args.port,
            backends,
            workers=workers,
            timeout=args.timeout,
            backlog=args.backlog,
            max_inflight_per_backend=args.max_inflight_per_backend,
            queue_timeout_s=args.queue_timeout_s,
            router_strategy=args.router_strategy,
            long_chars=args.long_chars,
            long_per_die=args.long_per_die,
            prefix_coalesce_ms=args.prefix_coalesce_ms,
            coalesce_min_chars=args.coalesce_min_chars,
            short_affinity_max_inflight=args.short_affinity_max_inflight,
        )
        stop_event = threading.Event()

        def _parent_stop(_signum: int, _frame: Any) -> None:
            stop_event.set()

        signal.signal(signal.SIGTERM, _parent_stop)
        signal.signal(signal.SIGINT, _parent_stop)
        pids = mgr.start()
        print(
            f"[STARTER_RR_PROXY] listening on http://{args.host}:{args.port} "
            f"(strategy={args.router_strategy}, workers={workers}, pids={pids}, backlog={max(128, args.backlog)}, "
            f"max_inflight={args.max_inflight_per_backend}) -> {len(backends)} backend(s): {[b[2] for b in backends]}",
            flush=True,
        )
        try:
            while not stop_event.is_set():
                if not any(proc.is_alive() for proc in mgr.processes):
                    break
                stop_event.wait(0.25)
        finally:
            mgr.stop()
        return 0

    if workers > 1 and not supports_reuse_port():
        print("[STARTER_RR_PROXY] WARNING: SO_REUSEPORT unavailable on this platform; falling back to workers=1", flush=True)

    srv = RRProxyServer(
        (args.host, args.port),
        backends,
        timeout=args.timeout,
        backlog=args.backlog,
        max_inflight_per_backend=args.max_inflight_per_backend,
        queue_timeout_s=args.queue_timeout_s,
        router_strategy=args.router_strategy,
        long_chars=args.long_chars,
        long_per_die=args.long_per_die,
        prefix_coalesce_ms=args.prefix_coalesce_ms,
        coalesce_min_chars=args.coalesce_min_chars,
        short_affinity_max_inflight=args.short_affinity_max_inflight,
    )
    print(
        f"[STARTER_RR_PROXY] listening on http://{args.host}:{args.port} "
        f"(strategy={srv.router_strategy}, coalesce_ms={round(srv.prefix_coalesce_s * 1000.0, 1)}, workers=1, backlog={srv.request_queue_size}, max_inflight={srv.max_inflight_per_backend}) "
        f"-> {len(backends)} backend(s): {[b[2] for b in backends]}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("starter_rr_proxy", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
