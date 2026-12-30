# SPDX-License-Identifier: Apache-2.0
"""Zero-buffering aiohttp SSE proxy wired to SmartRouterPolicy (v7g)."""
from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any

from aiohttp import (
    ClientConnectionError,
    ClientOSError,
    ClientSession,
    ClientTimeout,
    ServerDisconnectedError,
    TCPConnector,
    web,
)

try:
    from .policy import (
        DEFAULT_16DIE_7P_27T_CAPS,
        BackendState,
        SmartRouterConfig,
        SmartRouterPolicy,
        extract_request_features,
    )
except ImportError:
    from policy import (
        DEFAULT_16DIE_7P_27T_CAPS,
        BackendState,
        SmartRouterConfig,
        SmartRouterPolicy,
        extract_request_features,
    )

_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
})


class SmartRouterServer:
    def __init__(self, policy: SmartRouterPolicy) -> None:
        self.policy = policy
        self.session: ClientSession | None = None

    async def start(self) -> None:
        self.policy.bind_event_loop()
        conn = TCPConnector(limit=512, limit_per_host=64, keepalive_timeout=3.0, enable_cleanup_closed=True)
        timeout = ClientTimeout(total=600.0, connect=10.0, sock_read=300.0)
        self.session = ClientSession(connector=conn, timeout=timeout, auto_decompress=False)

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()

    async def handle_health(self, _request: web.Request) -> web.Response:
        assert self.session is not None

        async def _chk(b: BackendState) -> dict[str, Any]:
            try:
                async with self.session.get(f"{b.url}/health", timeout=ClientTimeout(total=5.0)) as r:
                    return {"backend": b.url, "status": r.status, "ok": r.status == 200}
            except Exception as exc:
                return {"backend": b.url, "status": 502, "ok": False, "error": str(exc)}

        res = await asyncio.gather(*[_chk(b) for b in self.policy.backends])
        ok_all = all(r["ok"] for r in res)
        return web.json_response(
            {"ok": ok_all, "healthy": sum(r["ok"] for r in res), "total": len(res), "backends": res},
            status=200 if ok_all else 503,
        )

    async def handle_reset(self, _request: web.Request) -> web.Response:
        assert self.session is not None
        self.policy.clear_prefix_cache_state()

        async def _rst(b: BackendState) -> dict[str, Any]:
            try:
                async with self.session.post(
                    f"{b.url}/reset_prefix_cache", json={}, timeout=ClientTimeout(total=15.0)
                ) as r:
                    return {"backend": b.url, "status": r.status, "ok": r.status == 200}
            except Exception as exc:
                return {"backend": b.url, "status": 502, "ok": False, "error": str(exc)}

        res = await asyncio.gather(*[_rst(b) for b in self.policy.backends])
        ok_all = all(r["ok"] for r in res)
        return web.json_response(
            {"ok": ok_all, "reset_count": sum(r["ok"] for r in res), "total": len(res), "backends": res},
            status=200 if ok_all else 502,
        )

    async def handle_stats(self, _request: web.Request) -> web.Response:
        return web.json_response({
            "stats": self.policy.stats,
            "warm_prefixes": len(self.policy.prefix_homes),
            "in_tidal_storm": self.policy._in_tidal_storm,
            "backends": [
                {
                    "idx": b.idx, "inflight": b.inflight, "prefill_active": b.prefill_active,
                    "assigned_prefixes": b.assigned_prefixes, "total_reqs": b.total_reqs,
                }
                for b in self.policy.backends
            ],
        })

    async def handle_proxy(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        body = await request.read()
        path_qs = request.rel_url.path_qs
        is_chat = request.method == "POST" and request.path in ("/v1/chat/completions", "/v1/completions")
        fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP}
        pol = self.policy

        if not is_chat:
            b = pol.backends[pol.next_rr()]
            async with self.session.request(request.method, f"{b.url}{path_qs}", data=body or None, headers=fwd_headers) as up:
                raw = await up.read()
                resp_headers = {k: v for k, v in up.headers.items() if k.lower() not in _HOP_BY_HOP}
                return web.Response(status=up.status, body=raw, headers=resp_headers)

        pol.stats["total_chat"] += 1
        prefix_key, est_tokens, has_image, is_stream = extract_request_features(body)
        b_opt, is_hit, stagger_s = pol.select_backend(prefix_key, est_tokens, has_image)
        is_long = est_tokens >= pol.cfg.long_token_thresh
        is_short = est_tokens < pol.cfg.short_token_thresh
        is_cold_leader = (not is_hit) and is_long
        eff_prefill_toks = 256 if is_hit else est_tokens

        wait_in_gate_s = 0.0
        heavy_prefill_held = False
        heavy_cold_held = False
        if b_opt is None:
            b, wait_in_gate_s = await pol.acquire_heavy_slot(pol.next_rr(), prefix_key, est_tokens)
            heavy_prefill_held = True
            heavy_cold_held = True
        else:
            b = b_opt

        b.inflight += 1
        b.total_reqs += 1
        if is_long:
            b.long_active += 1
        if is_short:
            b.short_active += 1
        if has_image:
            b.mm_active += 1
        if is_cold_leader:
            b.cold_leaders += 1

        prefill_marked = False
        prefill_done = False

        def _release_heavy_prefill() -> None:
            nonlocal heavy_prefill_held
            if heavy_prefill_held:
                heavy_prefill_held = False
                b.heavy_prefill_active = max(0, b.heavy_prefill_active - 1)
                pol.notify_heavy_slot()

        def _release_heavy_cold() -> None:
            nonlocal heavy_cold_held
            _release_heavy_prefill()
            if heavy_cold_held:
                heavy_cold_held = False
                b.heavy_cold_active = max(0, b.heavy_cold_active - 1)
                pol.notify_heavy_slot()

        def _mark_prefill_done() -> None:
            nonlocal prefill_done
            if prefill_done:
                return
            prefill_done = True
            if prefill_marked:
                b.prefill_active = max(0, b.prefill_active - 1)
                b.prefill_tokens = max(0, b.prefill_tokens - eff_prefill_toks)
            if is_cold_leader:
                b.cold_leaders = max(0, b.cold_leaders - 1)
            _release_heavy_prefill()
            if (
                heavy_cold_held
                and pol.cfg.fastdrain_wait_s > 0
                and wait_in_gate_s >= pol.cfg.fastdrain_wait_s
                and b.short_active == 0
            ):
                pol.stats["fastdrains"] += 1
                _release_heavy_cold()

        try:
            if stagger_s > 0:
                await asyncio.sleep(stagger_s)
            b.prefill_active += 1
            b.prefill_tokens += eff_prefill_toks
            prefill_marked = True

            started_stream = False
            for attempt in range(2):
                try:
                    async with self.session.post(f"{b.url}{path_qs}", data=body, headers=fwd_headers) as up:
                        resp_headers = {k: v for k, v in up.headers.items() if k.lower() not in _HOP_BY_HOP}
                        if not is_stream or up.status != 200:
                            raw = await up.read()
                            _mark_prefill_done()
                            return web.Response(status=up.status, body=raw, headers=resp_headers)
                        started_stream = True
                        resp = web.StreamResponse(status=up.status, headers=resp_headers)
                        await resp.prepare(request)
                        async for chunk in up.content.iter_any():
                            if not prefill_done and (
                                (b'"content":"' in chunk and b'"content":""' not in chunk)
                                or (b'"reasoning_content":"' in chunk and b'"reasoning_content":""' not in chunk)
                                or b"[DONE]" in chunk
                            ):
                                _mark_prefill_done()
                            await resp.write(chunk)
                        _mark_prefill_done()
                        await resp.write_eof()
                        return resp
                except (ServerDisconnectedError, ClientOSError, ClientConnectionError):
                    if attempt == 0 and not started_stream:
                        continue
                    raise
        except Exception as exc:
            _mark_prefill_done()
            return web.json_response({"error": f"upstream {b.url} failed: {exc}"}, status=502)
        finally:
            _mark_prefill_done()
            _release_heavy_cold()
            b.inflight = max(0, b.inflight - 1)
            if is_long:
                b.long_active = max(0, b.long_active - 1)
            if is_short:
                b.short_active = max(0, b.short_active - 1)
                if b.short_active == 0:
                    pol.notify_heavy_slot()
            if has_image:
                b.mm_active = max(0, b.mm_active - 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Isolated SmartRouter v7g Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--backend-base-port", type=int, default=18100)
    ap.add_argument("--num-backends", type=int, default=16)
    ap.add_argument("--mm-stagger-s", type=float, default=0.15)
    ap.add_argument("--text-stagger-s", type=float, default=0.04)
    ap.add_argument("--cold-gate", type=int, default=2)
    ap.add_argument("--mixed-cold-gate", type=int, default=2)
    ap.add_argument("--decode-pack-cap", type=int, default=10)
    ap.add_argument("--tidal-prefill-dies", type=int, default=7)
    ap.add_argument("--tidal-tier-caps", default=",".join(map(str, DEFAULT_16DIE_7P_27T_CAPS)))
    ap.add_argument("--storm-waiter-thresh", type=int, default=24)
    ap.add_argument("--fastdrain-wait-s", type=float, default=0.0)
    ap.add_argument("--heavy-cold-thresh", type=int, default=6000)
    ap.add_argument("--mm-warm-cap", type=int, default=6)
    args = ap.parse_args()

    tier_caps = tuple(int(x) for x in args.tidal_tier_caps.split(",") if x.strip()) if args.tidal_tier_caps else None
    backends = [f"http://127.0.0.1:{args.backend_base_port + i}" for i in range(args.num_backends)]
    cfg = SmartRouterConfig(
        mm_stagger_s=args.mm_stagger_s,
        text_stagger_s=args.text_stagger_s,
        cold_gate=args.cold_gate,
        mixed_cold_gate=args.mixed_cold_gate,
        decode_pack_cap=args.decode_pack_cap,
        tidal_prefill_dies=args.tidal_prefill_dies,
        tidal_tier_caps=tier_caps,
        storm_waiter_thresh=args.storm_waiter_thresh,
        fastdrain_wait_s=args.fastdrain_wait_s,
        heavy_cold_thresh=args.heavy_cold_thresh,
        mm_warm_cap=args.mm_warm_cap,
    )
    server = SmartRouterServer(SmartRouterPolicy(backends, cfg))
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", server.handle_health)
    app.router.add_post("/reset_prefix_cache", server.handle_reset)
    app.router.add_post("/reset_prefix_cache/reset_prefix_cache", server.handle_reset)
    app.router.add_get("/stats", server.handle_stats)
    app.router.add_route("*", "/{tail:.*}", server.handle_proxy)
    app.on_startup.append(lambda _a: server.start())
    app.on_cleanup.append(lambda _a: server.close())
    print(f"[T106_SMART_ROUTER_V7G] http://{args.host}:{args.port} -> {len(backends)} backends caps={tier_caps}", flush=True)
    web.run_app(app, host=args.host, port=args.port, access_log=None, print=None, backlog=1024)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
