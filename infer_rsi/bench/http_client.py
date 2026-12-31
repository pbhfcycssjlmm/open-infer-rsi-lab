# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency thread-local HTTP Keep-Alive SSE client for OpenAI chat APIs.

Replaces duplicated `urllib.request.urlopen` short-connection loops across benches:
  - Reuses persistent TCP connections per `(scheme, host, port, timeout)` per thread.
  - Pre-encodes JSON payloads BEFORE `t0` so multi-MB multimodal base64 serialization
    never inflates measured TTFT.
  - Captures exact per-chunk `itl_ms`, `itl_p95_ms`, `itl_p99_ms`, `itl_max_ms`, and
    `finish_reason` alongside `ttft_ms`, `tpot_ms`, and token usage.
"""
from __future__ import annotations

import http.client
import json
import re
import ssl
import threading
import time
from typing import Any
from urllib.parse import urlparse

from infer_rsi.bench._common import percentile_or_zero

_CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")
_TLS = threading.local()
_DEFAULT_IMAGE_TOKENS = 2040


def estimate_prompt_tokens(
    prompt_text: str,
    *,
    num_images: int = 0,
    tokens_per_image: int = _DEFAULT_IMAGE_TOKENS,
) -> int:
    """Calibrated fallback prompt token estimator when server omits `usage`."""
    cjk_chars = len(_CJK_RE.findall(prompt_text))
    non_cjk_chars = max(0, len(prompt_text) - cjk_chars)
    est = int(round(cjk_chars * 0.72 + non_cjk_chars * 0.25)) + max(0, int(num_images)) * tokens_per_image
    return max(1, est)


def _get_thread_pool() -> dict[tuple[str, str, int, int], http.client.HTTPConnection]:
    pool = getattr(_TLS, "conns", None)
    if pool is None:
        pool = {}
        _TLS.conns = pool
    return pool


def _close_conn(pool: dict[tuple[str, str, int, int], http.client.HTTPConnection], key: tuple[str, str, int, int]) -> None:
    conn = pool.pop(key, None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def _acquire_conn(
    scheme: str,
    host: str,
    port: int,
    timeout_s: float,
) -> tuple[tuple[str, str, int, int], http.client.HTTPConnection]:
    pool = _get_thread_pool()
    key = (scheme, host, port, max(1, int(round(timeout_s))))
    conn = pool.get(key)
    if conn is None:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout_s, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        pool[key] = conn
    return key, conn


def close_thread_connections() -> None:
    """Close all persistent HTTP connections owned by the calling thread."""
    pool = _get_thread_pool()
    for key in list(pool.keys()):
        _close_conn(pool, key)


def _build_content(
    prompt: str | None,
    vision_uris: list[str],
    mm_payload_order: str,
) -> tuple[Any, str]:
    text = prompt or ""
    if not vision_uris:
        return text, text
    if mm_payload_order not in ("text-first", "image-first"):
        raise ValueError(f"Unsupported mm_payload_order={mm_payload_order!r}; expected 'text-first' or 'image-first'")
    text_part = {"type": "text", "text": text}
    img_parts = [{"type": "image_url", "image_url": {"url": u}} for u in vision_uris]
    content = [*img_parts, text_part] if mm_payload_order == "image-first" else [text_part, *img_parts]
    return content, text


def _extract_text_from_messages(messages: list[dict[str, Any]]) -> tuple[str, int]:
    texts: list[str] = []
    imgs = 0
    for msg in messages:
        c = msg.get("content")
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for part in c:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    texts.append(str(part.get("text") or ""))
                elif part.get("type") in ("image_url", "image"):
                    imgs += 1
    return "\n".join(texts), imgs


def stream_openai_chat(
    base_url: str,
    model: str,
    *,
    prompt: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    vision_uris: list[str] | None = None,
    max_tokens: int = 128,
    temperature: float = 0.0,
    ignore_eos: bool = False,
    enable_thinking: bool = False,
    mm_payload_order: str = "text-first",
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 180.0,
    req_id: int = 0,
    stream_options_usage: bool = True,
) -> dict[str, Any]:
    """Stream one OpenAI chat request over a thread-local Keep-Alive connection."""
    uris = list(vision_uris or [])
    if messages is not None:
        req_messages = messages
        est_text, msg_imgs = _extract_text_from_messages(messages)
        num_imgs = max(len(uris), msg_imgs)
    else:
        content, est_text = _build_content(prompt, uris, mm_payload_order)
        req_messages = [{"role": "user", "content": content}]
        num_imgs = len(uris)

    payload: dict[str, Any] = {
        "model": model,
        "messages": req_messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if stream_options_usage:
        payload["stream_options"] = {"include_usage": True}
    if ignore_eos:
        payload["ignore_eos"] = True

    # Pre-encode body bytes BEFORE t0 so multi-MB base64 JSON encoding never pollutes TTFT.
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    parsed = urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    path = (parsed.path.rstrip("/") + "/v1/chat/completions") if parsed.path else "/v1/chat/completions"
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    if extra_headers:
        headers.update(extra_headers)

    pool = _get_thread_pool()
    last_exc: Exception | None = None
    for attempt in range(2):
        key, conn = _acquire_conn(scheme, host, port, timeout_s)
        t0 = time.perf_counter()
        first_tok_t: float | None = None
        prev_tok_t: float | None = None
        itls: list[float] = []
        chunks = 0
        usage_out: int | None = None
        usage_prompt: int | None = None
        usage_cached: int | None = None
        finish_reason = ""
        text_parts: list[str] = []
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            status = int(resp.status)
            if status >= 400:
                raw_err = resp.read().decode("utf-8", errors="ignore")[:180]
                return {
                    "req_id": req_id, "ok": False, "status": status, "error": f"HTTP {status}: {raw_err}",
                    "ttft_ms": 0.0, "tpot_ms": 0.0, "itl_ms": [], "itl_p50_ms": 0.0,
                    "itl_p95_ms": 0.0, "itl_p99_ms": 0.0, "itl_max_ms": 0.0,
                    "finish_reason": "", "prompt_tokens": 0, "cached_prompt_tokens": 0,
                    "output_tokens": 0, "max_tokens": int(max_tokens), "usage_estimated": False,
                    "text": "", "vision_frames": num_imgs,
                }
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                u = obj.get("usage")
                if isinstance(u, dict):
                    if u.get("completion_tokens") is not None:
                        usage_out = int(u["completion_tokens"])
                    if u.get("prompt_tokens") is not None:
                        usage_prompt = int(u["prompt_tokens"])
                    details = u.get("prompt_tokens_details")
                    if isinstance(details, dict) and details.get("cached_tokens") is not None:
                        usage_cached = int(details["cached_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    fr = choices[0].get("finish_reason")
                    if fr:
                        finish_reason = str(fr)
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning_content") or ""
                    if tok:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        else:
                            itls.append(round((now - (prev_tok_t or first_tok_t)) * 1000.0, 2))
                        prev_tok_t = now
                        chunks += 1
                        text_parts.append(str(tok))
            # Drain complete body so connection returns cleanly to keep-alive pool.
            resp.read()
            t1 = time.perf_counter()
            out_toks = usage_out if usage_out is not None else chunks
            usage_estimated = not (usage_prompt is not None and usage_prompt > 0)
            prompt_toks = (
                usage_prompt
                if not usage_estimated
                else estimate_prompt_tokens(est_text, num_images=num_imgs)
            )
            cached_toks = max(0, min(prompt_toks, usage_cached)) if usage_cached is not None else 0
            ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t1 - t0) * 1000.0)
            gen_ms = ((t1 - first_tok_t) * 1000.0) if first_tok_t is not None else 0.0
            tpot_ms = (gen_ms / max(out_toks - 1, 1)) if out_toks > 1 else 0.0
            return {
                "req_id": req_id, "ok": True, "status": status, "error": "",
                "ttft_ms": round(ttft_ms, 2), "tpot_ms": round(tpot_ms, 2),
                "itl_ms": itls,
                "itl_p50_ms": percentile_or_zero(itls, 0.50),
                "itl_p95_ms": percentile_or_zero(itls, 0.95),
                "itl_p99_ms": percentile_or_zero(itls, 0.99),
                "itl_max_ms": round(max(itls), 2) if itls else 0.0,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_toks, "cached_prompt_tokens": cached_toks,
                "output_tokens": out_toks, "max_tokens": int(max_tokens),
                "usage_estimated": usage_estimated,
                "text": "".join(text_parts), "vision_frames": num_imgs,
            }
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError, http.client.BadStatusLine) as exc:
            _close_conn(pool, key)
            last_exc = exc
            if attempt == 0:
                continue
        except Exception as exc:
            _close_conn(pool, key)
            last_exc = exc
            break
    return {
        "req_id": req_id, "ok": False, "status": 0, "error": str(last_exc)[:180],
        "ttft_ms": 0.0, "tpot_ms": 0.0, "itl_ms": [], "itl_p50_ms": 0.0,
        "itl_p95_ms": 0.0, "itl_p99_ms": 0.0, "itl_max_ms": 0.0,
        "finish_reason": "", "prompt_tokens": 0, "cached_prompt_tokens": 0,
        "output_tokens": 0, "max_tokens": int(max_tokens), "usage_estimated": False,
        "text": "", "vision_frames": num_imgs,
    }
