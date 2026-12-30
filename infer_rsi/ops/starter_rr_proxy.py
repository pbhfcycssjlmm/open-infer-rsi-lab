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
from concurrent.futures import ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import threading
from typing import Any
from urllib.parse import urlsplit

_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
})

DEFAULT_REQUEST_QUEUE_SIZE = 1024
DEFAULT_STREAM_CHUNK_BYTES = 4096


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
    ) -> None:
        self.request_queue_size = max(128, int(backlog))
        super().__init__(addr, RRProxyHandler)
        self.backends = backends
        self.timeout = timeout
        self._lock = threading.Lock()
        self._rr = itertools.cycle(backends)

    def next_backend(self) -> tuple[str, int, str]:
        with self._lock:
            return next(self._rr)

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
        host, port, _ = srv.next_backend()
        body = self._drain_request_body()
        fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
        if body:
            fwd_headers["Content-Length"] = str(len(body))
        fwd_headers["Connection"] = "close"

        conn = http.client.HTTPConnection(host, port, timeout=srv.timeout)
        headers_sent = False
        try:
            conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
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
                if is_chunked:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if is_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except Exception as exc:
            if not headers_sent:
                self._send_json(502, {"error": f"upstream {host}:{port} failed: {exc}"})
        finally:
            conn.close()

    def do_GET(self) -> None:
        srv: RRProxyServer = self.server  # type: ignore[assignment]
        if self.path.split("?")[0] == "/health":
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generic N-replica Round-Robin proxy with non-blocking SSE & /reset_prefix_cache fanout.")
    p.add_argument("--host", default="0.0.0.0", help="Listen host (default 0.0.0.0)")
    p.add_argument("--port", type=int, default=18000, help="Listen port (default 18000)")
    p.add_argument("--backends", default="", help="Comma-separated backend URLs (overrides --backend-base-port)")
    p.add_argument("--backend-base-port", type=int, default=18100, help="First backend port on 127.0.0.1 (default 18100)")
    p.add_argument("--num-backends", type=int, default=8, help="Number of backends when using --backend-base-port (default 8)")
    p.add_argument("--backlog", type=int, default=DEFAULT_REQUEST_QUEUE_SIZE, help="TCP listen backlog (min 128, default 1024)")
    p.add_argument("--timeout", type=float, default=600.0, help="Per-request backend timeout seconds (default 600)")
    args = p.parse_args(argv)
    backends = parse_backends(args.backends, args.backend_base_port, args.num_backends)
    srv = RRProxyServer((args.host, args.port), backends, timeout=args.timeout, backlog=args.backlog)
    print(
        f"[STARTER_RR_PROXY] listening on http://{args.host}:{args.port} "
        f"(backlog={srv.request_queue_size}) -> {len(backends)} backend(s): {[b[2] for b in backends]}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
