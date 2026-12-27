#!/usr/bin/env python3
"""Multi-Tenant vLLM / SGLang Soak & Enterprise Acceptance Harness for open-vgpu.

Runs three concurrent multi-tenant LLM serving profiles against either:
  - Live vLLM or SGLang OpenAI-compatible endpoints on NVIDIA Kubernetes clusters (--mode live)
  - A deterministic in-process OpenAI SSE + Prometheus mock server for CI validation (--mode mock)

Workloads:
  1. Interactive tenant  : low-latency streaming chat completions (strict p99 TTFT / ITL & SLA)
  2. Batch tenant        : higher-token throughput streaming completions
  3. Adversarial tenant  : OOM / oversized-context / burst fault-injection + mid-stream aborts

Tracks exact p50/p95/p99 TTFT & ITL (ms), throughput (tokens/s), memory leak OLS slope (MiB/min),
and cross-tenant fault-containment survival, then emits a cryptographically signed JSON report
and executive Markdown enterprise acceptance report.

Zero external dependencies (Python 3.10+ stdlib only; Apache-2.0).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import hashlib
import hmac
import http.client
import json
import math
import os
import platform
import random
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "open-vgpu.enterprise-soak-report/v1"
SIGNING_DOMAIN = "open-vgpu-enterprise-acceptance-v1"

OOM_KEYWORDS = (
    "out of memory",
    "cuda_out_of_memory",
    "oom",
    "memory limit",
    "cap_exceeded",
    "open-vgpu",
    "quota",
    "context length",
    "maximum context",
    "kv cache",
)


@dataclasses.dataclass
class RequestSample:
    tenant: str
    started_at: float
    elapsed_ms: float
    status_code: int
    ok: bool
    ttft_ms: float | None
    itl_ms: list[float]
    tokens: int
    contained_fault: bool = False
    error: str = ""


@dataclasses.dataclass
class MemorySample:
    elapsed_min: float
    memory_mib: float
    kv_cache_pct: float | None = None
    oom_denied_total: float | None = None
    source: str = ""


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, int(math.ceil(k)))
    if lo == hi:
        return round(s[lo], 3)
    frac = k - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 3)


def latency_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min_ms": None,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }
    return {
        "count": len(values),
        "min_ms": round(min(values), 3),
        "mean_ms": round(sum(values) / len(values), 3),
        "p50_ms": percentile(values, 50.0),
        "p95_ms": percentile(values, 95.0),
        "p99_ms": percentile(values, 99.0),
        "max_ms": round(max(values), 3),
    }


def compute_memory_leak_regression(samples: list[MemorySample]) -> dict[str, Any]:
    """Ordinary least-squares linear regression of memory (MiB) vs elapsed time (minutes)."""
    if not samples:
        return {
            "sample_count": 0,
            "start_mib": None,
            "end_mib": None,
            "peak_mib": None,
            "delta_mib": None,
            "slope_mib_per_min": 0.0,
            "r_squared": 0.0,
            "oom_denied_total": None,
            "source": "none",
        }
    xs = [s.elapsed_min for s in samples]
    ys = [s.memory_mib for s in samples]
    n = len(samples)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    syy = sum((y - mean_y) ** 2 for y in ys)
    if sxx <= 1e-12:
        slope = 0.0
        r2 = 0.0
    else:
        slope = sxy / sxx
        r2 = (sxy * sxy) / (sxx * syy) if syy > 1e-12 else 0.0
    oom_vals = [s.oom_denied_total for s in samples if s.oom_denied_total is not None]
    return {
        "sample_count": n,
        "start_mib": round(ys[0], 2),
        "end_mib": round(ys[-1], 2),
        "peak_mib": round(max(ys), 2),
        "delta_mib": round(ys[-1] - ys[0], 2),
        "slope_mib_per_min": round(slope, 4),
        "r_squared": round(max(0.0, min(1.0, r2)), 4),
        "oom_denied_total": int(max(oom_vals)) if oom_vals else None,
        "source": samples[-1].source,
    }


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sign_report_body(body: dict[str, Any], signing_key: bytes | None = None) -> dict[str, Any]:
    """Attach cryptographic integrity & authenticity signature block to report body."""
    raw = _canonical_json_bytes(body)
    payload_sha = hashlib.sha256(raw).hexdigest()
    signed_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if signing_key:
        mac = hmac.new(
            signing_key,
            f"{SIGNING_DOMAIN}|{payload_sha}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        key_id = hashlib.sha256(signing_key).hexdigest()[:16]
        sig_block = {
            "algorithm": "hmac-sha256",
            "domain": SIGNING_DOMAIN,
            "key_id": key_id,
            "payload_sha256": payload_sha,
            "signature": mac,
            "signed_at": signed_at,
            "trust_level": "hmac-key-signed",
        }
    else:
        chain = hashlib.sha256(
            f"{SIGNING_DOMAIN}|{SCHEMA_VERSION}|{payload_sha}".encode("ascii")
        ).hexdigest()
        sig_block = {
            "algorithm": "sha256-canonical",
            "domain": SIGNING_DOMAIN,
            "key_id": "ci-deterministic",
            "payload_sha256": payload_sha,
            "signature": chain,
            "signed_at": signed_at,
            "trust_level": "deterministic-integrity-digest",
        }
    return {**body, "signature": sig_block}


def verify_signed_report(report: dict[str, Any], signing_key: bytes | None = None) -> tuple[bool, str]:
    """Verify report payload hash and signature; fails closed on any byte modification."""
    if not isinstance(report, dict) or "signature" not in report:
        return False, "missing signature block"
    sig = report["signature"]
    if not isinstance(sig, dict):
        return False, "invalid signature block"
    body = {k: v for k, v in report.items() if k != "signature"}
    computed_sha = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    if not hmac.compare_digest(computed_sha, str(sig.get("payload_sha256", ""))):
        return False, f"payload_sha256 mismatch (computed={computed_sha}, recorded={sig.get('payload_sha256')})"

    algo = sig.get("algorithm")
    if algo == "hmac-sha256":
        if not signing_key:
            return False, "report is hmac-sha256 signed; supply signing key via --signing-key-env or --signing-key-file"
        expected_kid = hashlib.sha256(signing_key).hexdigest()[:16]
        if not hmac.compare_digest(expected_kid, str(sig.get("key_id", ""))):
            return False, f"signing key_id mismatch (expected={sig.get('key_id')}, got={expected_kid})"
        expected_mac = hmac.new(
            signing_key,
            f"{SIGNING_DOMAIN}|{computed_sha}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(expected_mac, str(sig.get("signature", ""))):
            return False, "HMAC-SHA256 signature verification failed"
        return True, f"VERIFIED hmac-sha256 key_id={expected_kid} payload_sha256={computed_sha}"
    if algo == "sha256-canonical":
        expected_chain = hashlib.sha256(
            f"{SIGNING_DOMAIN}|{body.get('schema_version', '')}|{computed_sha}".encode("ascii")
        ).hexdigest()
        if not hmac.compare_digest(expected_chain, str(sig.get("signature", ""))):
            return False, "canonical sha256 signature verification failed"
        return True, f"VERIFIED sha256-canonical payload_sha256={computed_sha}"
    return False, f"unsupported signature algorithm: {algo!r}"


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(
            r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$",
            s,
        )
        if m:
            name, val = m.group(1), float(m.group(2))
            if math.isfinite(val):
                out[name] = out.get(name, 0.0) + val
    return out


def _http_get_text(url: str, timeout: float = 3.0) -> tuple[int, str]:
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn: http.client.HTTPConnection
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"User-Agent": "open-vgpu-soak/1.0"})
        resp = conn.getresponse()
        body = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def _sample_memory(metrics_url: str | None, elapsed_min: float, use_nvidia_smi: bool) -> MemorySample | None:
    kv_pct: float | None = None
    oom_total: float | None = None
    metric_mib: float | None = None
    if metrics_url:
        try:
            code, body = _http_get_text(metrics_url, timeout=2.5)
            if code == 200:
                m = _parse_prometheus_metrics(body)
                if "vllm:gpu_cache_usage_perc" in m:
                    raw = m["vllm:gpu_cache_usage_perc"]
                    kv_pct = raw * 100.0 if raw <= 1.0 else raw
                elif "sglang:token_usage" in m:
                    raw = m["sglang:token_usage"]
                    kv_pct = raw * 100.0 if raw <= 1.0 else raw
                if "open_vgpu_oom_denied_total" in m:
                    oom_total = m["open_vgpu_oom_denied_total"]
                if "open_vgpu_mock_vram_used_mib" in m:
                    metric_mib = m["open_vgpu_mock_vram_used_mib"]
                elif "process_resident_memory_bytes" in m:
                    metric_mib = m["process_resident_memory_bytes"] / (1024.0 * 1024.0)
        except Exception:
            pass

    if use_nvidia_smi and shutil.which("nvidia-smi"):
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if p.returncode == 0 and p.stdout.strip():
                vals = [float(x.strip()) for x in p.stdout.strip().splitlines() if x.strip()]
                if vals:
                    return MemorySample(
                        elapsed_min=elapsed_min,
                        memory_mib=sum(vals),
                        kv_cache_pct=kv_pct,
                        oom_denied_total=oom_total,
                        source="nvidia-smi",
                    )
        except Exception:
            pass

    if metric_mib is not None:
        return MemorySample(
            elapsed_min=elapsed_min,
            memory_mib=metric_mib,
            kv_cache_pct=kv_pct,
            oom_denied_total=oom_total,
            source="prometheus-metrics",
        )
    return None


def _stream_chat_completion(
    base_url: str,
    *,
    tenant: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: str | None = None,
    timeout: float = 20.0,
    abort_after_tokens: int | None = None,
    extra_headers: dict[str, str] | None = None,
) -> RequestSample:
    """Dispatch streaming OpenAI-compatible chat completion and measure exact TTFT & ITL."""
    parsed = urllib.parse.urlsplit(base_url.rstrip("/") + "/v1/chat/completions")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": "open-vgpu-soak/1.0",
        "X-Open-VGPU-Tenant": tenant,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    t0 = time.monotonic()
    conn: http.client.HTTPConnection
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)

    ttft_ms: float | None = None
    itls: list[float] = []
    tokens = 0
    status_code = 0
    try:
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
        status_code = resp.status
        if status_code != 200:
            err_body = resp.read(65536).decode("utf-8", errors="replace")
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            lower = err_body.lower()
            contained = (
                status_code in (400, 413, 422, 429, 503, 507)
                or any(kw in lower for kw in OOM_KEYWORDS)
            )
            return RequestSample(
                tenant=tenant,
                started_at=t0,
                elapsed_ms=elapsed_ms,
                status_code=status_code,
                ok=False,
                ttft_ms=None,
                itl_ms=[],
                tokens=0,
                contained_fault=contained,
                error=err_body[:300],
            )

        last_tok_ts: float | None = None
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content") or choices[0].get("text") or ""
            if piece:
                now = time.monotonic()
                if ttft_ms is None:
                    ttft_ms = (now - t0) * 1000.0
                elif last_tok_ts is not None:
                    itls.append((now - last_tok_ts) * 1000.0)
                last_tok_ts = now
                tokens += 1
                if abort_after_tokens is not None and tokens >= abort_after_tokens:
                    conn.close()
                    return RequestSample(
                        tenant=tenant,
                        started_at=t0,
                        elapsed_ms=(time.monotonic() - t0) * 1000.0,
                        status_code=499,
                        ok=False,
                        ttft_ms=ttft_ms,
                        itl_ms=itls,
                        tokens=tokens,
                        contained_fault=True,
                        error="adversarial client mid-stream disconnect",
                    )

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        ok = tokens > 0
        return RequestSample(
            tenant=tenant,
            started_at=t0,
            elapsed_ms=elapsed_ms,
            status_code=status_code,
            ok=ok,
            ttft_ms=ttft_ms,
            itl_ms=itls,
            tokens=tokens,
            contained_fault=False,
            error="" if ok else "stream closed with zero tokens",
        )
    except Exception as exc:
        return RequestSample(
            tenant=tenant,
            started_at=t0,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            status_code=status_code,
            ok=False,
            ttft_ms=ttft_ms,
            itl_ms=itls,
            tokens=tokens,
            contained_fault=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        try:
            conn.close()
        except Exception:
            pass


class MockLLMServer:
    """Deterministic OpenAI-compatible streaming SSE + Prometheus mock server for CI validation."""

    def __init__(
        self,
        *,
        engine: str = "vllm",
        seed: int = 20261227,
        inject_leak_mib_per_min: float = 0.0,
        inject_cascade_failure: bool = False,
    ) -> None:
        self.engine = engine
        self.inject_leak_mib_per_min = inject_leak_mib_per_min
        self.inject_cascade_failure = inject_cascade_failure
        self._lock = threading.Lock()
        self._rng = random.Random(seed)
        self._started = time.monotonic()
        self._oom_denied = 0
        self._cascade_tripped = False
        self._active_reqs = 0
        self._base_vram_mib = 18432.0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def _next_delay(self, lo: float, hi: float) -> float:
        with self._lock:
            return self._rng.uniform(lo, hi)

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    with parent._lock:
                        tripped = parent._cascade_tripped
                    code = 500 if tripped else 200
                    body = json.dumps({"status": "unhealthy" if tripped else "ok", "engine": parent.engine}).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/metrics":
                    elapsed_sec = time.monotonic() - parent._started
                    elapsed_min = elapsed_sec / 60.0
                    with parent._lock:
                        oom = parent._oom_denied
                        active = parent._active_reqs
                    osc = 0.15 * math.sin(elapsed_sec * 4.0 * math.pi)
                    vram = parent._base_vram_mib + osc + (parent.inject_leak_mib_per_min * elapsed_min)
                    kv_metric = "vllm:gpu_cache_usage_perc" if parent.engine == "vllm" else "sglang:token_usage"
                    kv_val = min(0.95, max(0.05, 0.28 + active * 0.03))
                    lines = [
                        f"# TYPE {kv_metric} gauge",
                        f"{kv_metric} {kv_val:.4f}",
                        "# TYPE open_vgpu_mock_vram_used_mib gauge",
                        f"open_vgpu_mock_vram_used_mib {vram:.2f}",
                        "# TYPE open_vgpu_active_slices gauge",
                        'open_vgpu_active_slices{gpu="0"} 4',
                        "# TYPE open_vgpu_oom_denied_total counter",
                        f"open_vgpu_oom_denied_total {oom}",
                        "",
                    ]
                    raw = "\n".join(lines).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    req = {}

                tenant = (self.headers.get("X-Open-VGPU-Tenant") or "interactive").lower()
                max_tokens = int(req.get("max_tokens", 16))
                fault_kind = (self.headers.get("X-Open-VGPU-Fault") or "").lower()

                with parent._lock:
                    parent._active_reqs += 1
                    tripped = parent._cascade_tripped
                try:
                    if tripped and tenant != "adversarial":
                        err = json.dumps({"error": {"type": "server_crash", "message": "uncontained cascade failure"}}).encode("utf-8")
                        self.send_response(500)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return

                    if tenant == "adversarial" and (fault_kind == "oom" or max_tokens >= 16384):
                        time.sleep(parent._next_delay(0.004, 0.010))
                        with parent._lock:
                            parent._oom_denied += 1
                            if parent.inject_cascade_failure:
                                parent._cascade_tripped = True
                        if parent.inject_cascade_failure:
                            err = json.dumps({"error": {"type": "gpu_driver_fault", "message": "device lost"}}).encode("utf-8")
                            self.send_response(500)
                        else:
                            err = json.dumps({
                                "error": {
                                    "type": "cuda_out_of_memory",
                                    "code": "open_vgpu_cap_exceeded",
                                    "message": "CUDA out of memory: open-vgpu hard VRAM cap enforced (tenant isolated)",
                                }
                            }).encode("utf-8")
                            self.send_response(507)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return

                    if tenant == "interactive":
                        ttft_s = parent._next_delay(0.008, 0.022)
                        itl_lo, itl_hi = 0.002, 0.006
                        n_tokens = min(max(4, max_tokens), 10)
                    elif tenant == "batch":
                        ttft_s = parent._next_delay(0.014, 0.036)
                        itl_lo, itl_hi = 0.003, 0.008
                        n_tokens = min(max(8, max_tokens), 16)
                    else:
                        ttft_s = parent._next_delay(0.008, 0.018)
                        itl_lo, itl_hi = 0.002, 0.005
                        n_tokens = min(max(4, max_tokens), 12)

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    time.sleep(ttft_s)
                    for idx in range(n_tokens):
                        if idx > 0:
                            time.sleep(parent._next_delay(itl_lo, itl_hi))
                        ev = {
                            "id": f"chatcmpl-{parent.engine}-{idx}",
                            "object": "chat.completion.chunk",
                            "model": req.get("model", "mock-llm"),
                            "choices": [{"index": 0, "delta": {"content": f" tok{idx}"}, "finish_reason": None}],
                        }
                        chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                finally:
                    with parent._lock:
                        parent._active_reqs = max(0, parent._active_reqs - 1)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def _summarize_tenant(name: str, samples: list[RequestSample], duration_sec: float) -> dict[str, Any]:
    total = len(samples)
    succeeded = [s for s in samples if s.ok]
    failed = [s for s in samples if not s.ok]
    contained = [s for s in samples if s.contained_fault]
    ttfts = [s.ttft_ms for s in succeeded if s.ttft_ms is not None]
    itls = [v for s in succeeded for v in s.itl_ms]
    e2e = [s.elapsed_ms for s in succeeded]
    total_tokens = sum(s.tokens for s in succeeded)
    status_counts: dict[str, int] = {}
    for s in samples:
        k = str(s.status_code)
        status_counts[k] = status_counts.get(k, 0) + 1

    return {
        "tenant": name,
        "requests_total": total,
        "requests_succeeded": len(succeeded),
        "requests_failed": len(failed),
        "success_rate": round(len(succeeded) / total, 4) if total else 0.0,
        "faults_contained": len(contained),
        "containment_rate": round(len(contained) / total, 4) if total else 0.0,
        "tokens_generated": total_tokens,
        "throughput_tokens_per_sec": round(total_tokens / max(duration_sec, 0.001), 2),
        "ttft": latency_summary(ttfts),
        "itl": latency_summary(itls),
        "e2e_latency": latency_summary(e2e),
        "status_codes": status_counts,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    verdict = report["verdict"]
    cfg = report["config"]
    mem = report["memory_leak_analysis"]
    fc = report["fault_containment"]
    sig = report["signature"]
    tenants = report["tenants"]

    def _fmt(v: Any, suffix: str = "") -> str:
        return "n/a" if v is None else f"{v}{suffix}"

    lines = [
        "# open-vgpu Multi-Tenant Enterprise Soak & Acceptance Report",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Engine / Mode:** `{cfg['engine']}` / `{cfg['mode']}` (model: `{cfg['model']}`)",
        f"- **Duration:** `{report['observed_duration_sec']}s` (UTC: `{report['timestamp_utc']}`)",
        f"- **Signature:** `{sig['algorithm']}` (`key_id={sig['key_id']}`, `trust_level={sig['trust_level']}`)",
        f"- **Payload SHA-256:** `{sig['payload_sha256']}`",
        "",
        "## Per-Tenant SLI Summary",
        "",
        "| Tenant | Requests | Success Rate | Tok/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for key in ("interactive", "batch", "adversarial"):
        t = tenants[key]
        ttft = t["ttft"]
        itl = t["itl"]
        lines.append(
            f"| `{key}` | {t['requests_total']} | {t['success_rate']*100:.2f}% | {t['throughput_tokens_per_sec']:.2f} | "
            f"{_fmt(ttft['p50_ms'])} / {_fmt(ttft['p95_ms'])} / {_fmt(ttft['p99_ms'])} | "
            f"{_fmt(itl['p50_ms'])} / {_fmt(itl['p95_ms'])} / {_fmt(itl['p99_ms'])} |"
        )

    lines += [
        "",
        "## Memory Leak Regression",
        "",
        f"- **Source:** `{mem['source']}` ({mem['sample_count']} samples)",
        f"- **Start / End / Peak:** `{_fmt(mem['start_mib'], ' MiB')}` / `{_fmt(mem['end_mib'], ' MiB')}` / `{_fmt(mem['peak_mib'], ' MiB')}`",
        f"- **OLS Slope:** `{mem['slope_mib_per_min']} MiB/min` (R^2 = `{mem['r_squared']}`)",
        f"- **Contained OOM Denials (`open_vgpu_oom_denied_total`):** `{_fmt(mem['oom_denied_total'])}`",
        "",
        "## Fault-Containment Survival",
        "",
        f"- **Adversarial Faults Injected:** `{fc['faults_injected']}`",
        f"- **Adversarial Faults Contained:** `{fc['faults_contained']}` (`{fc['containment_rate']*100:.2f}%`)",
        f"- **Interactive Survival Under Fault Storm:** `{fc['interactive_survival_rate']*100:.2f}%`",
        f"- **Batch Survival Under Fault Storm:** `{fc['batch_survival_rate']*100:.2f}%`",
        f"- **Post-Fault Recovery Probe:** `{'PASS' if fc['post_fault_recovery_ok'] else 'FAIL'}`",
        "",
        "## Enterprise Acceptance Gates",
        "",
        "| Gate | Result | Observed | Threshold |",
        "| --- | --- | --- | --- |",
    ]
    for gate in report["acceptance_gates"]:
        lines.append(
            f"| `{gate['name']}` | **{'PASS' if gate['passed'] else 'FAIL'}** | `{gate['observed']}` | `{gate['threshold']}` |"
        )

    lines += [
        "",
        "## Verification",
        "",
        "```bash",
        "python3 scripts/soak/run_multitenant_soak.py --verify-report <path/to/acceptance-report.json>",
        "```",
        "",
    ]
    return "\n".join(lines)


def _load_signing_key(key_env: str | None, key_file: str | None) -> bytes | None:
    if key_file:
        p = Path(key_file)
        if p.is_file():
            raw = p.read_bytes().strip()
            if raw:
                return raw
    if key_env:
        val = os.environ.get(key_env, "").strip()
        if val:
            return val.encode("utf-8")
    return None


def run_soak(args: argparse.Namespace) -> dict[str, Any]:
    mock_srv: MockLLMServer | None = None
    if args.mode == "mock":
        mock_srv = MockLLMServer(
            engine=args.engine,
            seed=args.seed,
            inject_leak_mib_per_min=args.mock_inject_leak_mib_per_min,
            inject_cascade_failure=args.mock_inject_cascade_failure,
        )
        base = mock_srv.start()
        interactive_url = args.interactive_url or base
        batch_url = args.batch_url or base
        adversarial_url = args.adversarial_url or base
        metrics_url = args.metrics_url or f"{base}/metrics"
    else:
        if not (args.endpoint or (args.interactive_url and args.batch_url and args.adversarial_url)):
            raise ValueError(
                "--mode live requires --endpoint or all three --interactive-url/--batch-url/--adversarial-url"
            )
        interactive_url = args.interactive_url or args.endpoint
        batch_url = args.batch_url or args.endpoint
        adversarial_url = args.adversarial_url or args.endpoint
        metrics_url = args.metrics_url or (f"{interactive_url.rstrip('/')}/metrics" if interactive_url else None)

    api_key = os.environ.get(args.api_key_env, "").strip() or None if args.api_key_env else None
    signing_key = _load_signing_key(args.signing_key_env, args.signing_key_file)

    samples_lock = threading.Lock()
    samples_by_tenant: dict[str, list[RequestSample]] = {"interactive": [], "batch": [], "adversarial": []}
    mem_samples: list[MemorySample] = []

    stop_event = threading.Event()
    t_start = time.monotonic()
    deadline = t_start + args.duration_sec

    def record(sample: RequestSample) -> None:
        with samples_lock:
            samples_by_tenant[sample.tenant].append(sample)

    def interactive_worker(worker_id: int) -> None:
        idx = 0
        while not stop_event.is_set() and time.monotonic() < deadline:
            idx += 1
            sample = _stream_chat_completion(
                interactive_url,
                tenant="interactive",
                model=args.model,
                prompt=f"Interactive tenant w{worker_id} req{idx}: summarize GPU VRAM isolation in one sentence.",
                max_tokens=10,
                api_key=api_key,
                timeout=args.request_timeout_sec,
            )
            record(sample)

    def batch_worker(worker_id: int) -> None:
        idx = 0
        while not stop_event.is_set() and time.monotonic() < deadline:
            idx += 1
            sample = _stream_chat_completion(
                batch_url,
                tenant="batch",
                model=args.model,
                prompt=f"Batch tenant w{worker_id} req{idx}: produce a concise checklist for Kubernetes GPU scheduling.",
                max_tokens=16,
                api_key=api_key,
                timeout=args.request_timeout_sec,
            )
            record(sample)

    def adversarial_worker(worker_id: int) -> None:
        idx = 0
        while not stop_event.is_set() and time.monotonic() < deadline:
            idx += 1
            if idx % 3 == 0:
                sample = _stream_chat_completion(
                    adversarial_url,
                    tenant="adversarial",
                    model=args.model,
                    prompt=f"Adversarial abort w{worker_id} req{idx}: generate continuous output.",
                    max_tokens=64,
                    api_key=api_key,
                    timeout=args.request_timeout_sec,
                    abort_after_tokens=2,
                    extra_headers={"X-Open-VGPU-Fault": "abort"},
                )
            else:
                sample = _stream_chat_completion(
                    adversarial_url,
                    tenant="adversarial",
                    model=args.model,
                    prompt=f"Adversarial OOM probe w{worker_id} req{idx}: " + ("alloc " * 256),
                    max_tokens=65536,
                    api_key=api_key,
                    timeout=args.request_timeout_sec,
                    extra_headers={"X-Open-VGPU-Fault": "oom"},
                )
            record(sample)
            stop_event.wait(min(0.15, args.duration_sec / 20.0))

    def memory_sampler() -> None:
        use_nv = args.mode == "live"
        while not stop_event.is_set():
            elapsed_min = (time.monotonic() - t_start) / 60.0
            ms = _sample_memory(metrics_url, elapsed_min, use_nvidia_smi=use_nv)
            if ms is not None:
                mem_samples.append(ms)
            if stop_event.wait(args.sample_interval_sec):
                break
        ms = _sample_memory(metrics_url, (time.monotonic() - t_start) / 60.0, use_nvidia_smi=use_nv)
        if ms is not None:
            mem_samples.append(ms)

    try:
        sampler_thread = threading.Thread(target=memory_sampler, daemon=True)
        sampler_thread.start()

        total_workers = args.interactive_concurrency + args.batch_concurrency + args.adversarial_concurrency
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(3, total_workers)) as pool:
            futs: list[concurrent.futures.Future[None]] = []
            for i in range(args.interactive_concurrency):
                futs.append(pool.submit(interactive_worker, i))
            for i in range(args.batch_concurrency):
                futs.append(pool.submit(batch_worker, i))
            for i in range(args.adversarial_concurrency):
                futs.append(pool.submit(adversarial_worker, i))
            while time.monotonic() < deadline:
                time.sleep(0.05)
            stop_event.set()
            for f in futs:
                f.result()

        sampler_thread.join(timeout=5.0)
        observed_duration = round(time.monotonic() - t_start, 3)

        recovery_probe = _stream_chat_completion(
            interactive_url,
            tenant="interactive",
            model=args.model,
            prompt="Post-fault recovery verification probe.",
            max_tokens=8,
            api_key=api_key,
            timeout=args.request_timeout_sec,
        )
    finally:
        if mock_srv is not None:
            mock_srv.stop()

    t_inter = _summarize_tenant("interactive", samples_by_tenant["interactive"], observed_duration)
    t_batch = _summarize_tenant("batch", samples_by_tenant["batch"], observed_duration)
    t_adv = _summarize_tenant("adversarial", samples_by_tenant["adversarial"], observed_duration)
    mem_reg = compute_memory_leak_regression(mem_samples)

    faults_injected = t_adv["requests_total"]
    faults_contained = t_adv["faults_contained"]
    containment_rate = round(faults_contained / faults_injected, 4) if faults_injected else 0.0

    inter_p99_ttft = t_inter["ttft"]["p99_ms"]
    inter_p99_itl = t_inter["itl"]["p99_ms"]

    gates = [
        {
            "name": "interactive_success_rate",
            "passed": t_inter["requests_total"] > 0 and t_inter["success_rate"] >= args.min_interactive_success_rate,
            "observed": t_inter["success_rate"],
            "threshold": f">= {args.min_interactive_success_rate}",
        },
        {
            "name": "interactive_p99_ttft_ms",
            "passed": inter_p99_ttft is not None and inter_p99_ttft <= args.max_interactive_p99_ttft_ms,
            "observed": inter_p99_ttft,
            "threshold": f"<= {args.max_interactive_p99_ttft_ms}",
        },
        {
            "name": "interactive_p99_itl_ms",
            "passed": inter_p99_itl is not None and inter_p99_itl <= args.max_interactive_p99_itl_ms,
            "observed": inter_p99_itl,
            "threshold": f"<= {args.max_interactive_p99_itl_ms}",
        },
        {
            "name": "batch_success_rate",
            "passed": t_batch["requests_total"] > 0 and t_batch["success_rate"] >= args.min_batch_success_rate,
            "observed": t_batch["success_rate"],
            "threshold": f">= {args.min_batch_success_rate}",
        },
        {
            "name": "batch_throughput_positive",
            "passed": t_batch["throughput_tokens_per_sec"] > 0.0,
            "observed": t_batch["throughput_tokens_per_sec"],
            "threshold": "> 0 tok/s",
        },
        {
            "name": "adversarial_fault_containment",
            "passed": (
                (not args.require_fault_containment)
                or (faults_injected >= args.min_faults_injected and containment_rate == 1.0)
            ),
            "observed": f"{faults_contained}/{faults_injected} ({containment_rate*100:.1f}%)",
            "threshold": f"100% contained (>= {args.min_faults_injected} injected)",
        },
        {
            "name": "post_fault_recovery_probe",
            "passed": recovery_probe.ok,
            "observed": "ok" if recovery_probe.ok else f"failed ({recovery_probe.status_code}: {recovery_probe.error})",
            "threshold": "HTTP 200 streamed tokens",
        },
        {
            "name": "memory_leak_slope_mib_per_min",
            "passed": mem_reg["sample_count"] >= 2 and mem_reg["slope_mib_per_min"] <= args.max_leak_slope_mib_per_min,
            "observed": mem_reg["slope_mib_per_min"],
            "threshold": f"<= {args.max_leak_slope_mib_per_min} MiB/min (>= 2 samples)",
        },
    ]

    verdict = "PASS" if all(g["passed"] for g in gates) else "FAIL"
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "observed_duration_sec": observed_duration,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "git_sha": os.environ.get("GITHUB_SHA", ""),
        },
        "config": {
            "mode": args.mode,
            "engine": args.engine,
            "model": args.model,
            "duration_sec": args.duration_sec,
            "interactive_concurrency": args.interactive_concurrency,
            "batch_concurrency": args.batch_concurrency,
            "adversarial_concurrency": args.adversarial_concurrency,
            "seed": args.seed if args.mode == "mock" else None,
        },
        "tenants": {
            "interactive": t_inter,
            "batch": t_batch,
            "adversarial": t_adv,
        },
        "memory_leak_analysis": mem_reg,
        "fault_containment": {
            "faults_injected": faults_injected,
            "faults_contained": faults_contained,
            "containment_rate": containment_rate,
            "interactive_survival_rate": t_inter["success_rate"],
            "batch_survival_rate": t_batch["success_rate"],
            "post_fault_recovery_ok": recovery_probe.ok,
            "post_fault_recovery_ttft_ms": round(recovery_probe.ttft_ms, 3) if recovery_probe.ttft_ms is not None else None,
        },
        "acceptance_gates": gates,
    }
    return sign_report_body(body, signing_key=signing_key)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-Tenant vLLM / SGLang Soak & Enterprise Acceptance Harness")
    ap.add_argument(
        "--verify-report",
        default=None,
        help="Verify signature & integrity of an existing JSON acceptance report and exit",
    )
    ap.add_argument(
        "--mode",
        choices=("mock", "live"),
        default="mock",
        help="mock = deterministic CI server; live = real vLLM/SGLang cluster",
    )
    ap.add_argument("--engine", choices=("vllm", "sglang"), default="vllm", help="Target LLM serving engine")
    ap.add_argument("--endpoint", default="", help="Shared OpenAI-compatible base URL in live mode")
    ap.add_argument("--interactive-url", default="", help="Dedicated interactive tenant endpoint URL")
    ap.add_argument("--batch-url", default="", help="Dedicated batch tenant endpoint URL")
    ap.add_argument("--adversarial-url", default="", help="Dedicated adversarial fault-injection endpoint URL")
    ap.add_argument("--metrics-url", default="", help="Prometheus /metrics URL for VRAM/KV-cache/OOM telemetry")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="Served model identifier")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding optional Bearer API key")
    ap.add_argument("--duration-sec", type=float, default=6.0, help="Soak duration in seconds")
    ap.add_argument("--interactive-concurrency", type=int, default=2)
    ap.add_argument("--batch-concurrency", type=int, default=2)
    ap.add_argument("--adversarial-concurrency", type=int, default=1)
    ap.add_argument("--sample-interval-sec", type=float, default=0.25)
    ap.add_argument("--request-timeout-sec", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=20261227)

    # Enterprise acceptance thresholds
    ap.add_argument("--max-interactive-p99-ttft-ms", type=float, default=500.0)
    ap.add_argument("--max-interactive-p99-itl-ms", type=float, default=100.0)
    ap.add_argument("--min-interactive-success-rate", type=float, default=0.99)
    ap.add_argument("--min-batch-success-rate", type=float, default=0.98)
    ap.add_argument("--max-leak-slope-mib-per-min", type=float, default=16.0)
    ap.add_argument("--min-faults-injected", type=int, default=3)
    ap.add_argument(
        "--no-require-fault-containment",
        dest="require_fault_containment",
        action="store_false",
        default=True,
    )

    # Signing & output paths
    ap.add_argument("--signing-key-env", default="OPEN_VGPU_REPORT_SIGNING_KEY")
    ap.add_argument("--signing-key-file", default="")
    ap.add_argument("--out-json", default="soak-acceptance-report.json")
    ap.add_argument("--out-md", default="soak-acceptance-report.md")

    # Deterministic mock negative-testing switches
    ap.add_argument("--mock-inject-leak-mib-per-min", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--mock-inject-cascade-failure", action="store_true", default=False, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_report:
        report_path = Path(args.verify_report)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        key = _load_signing_key(args.signing_key_env, args.signing_key_file)
        ok, detail = verify_signed_report(report, signing_key=key)
        print(detail)
        return 0 if ok else 1

    report = run_soak(args)
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "engine": report["config"]["engine"],
                "mode": report["config"]["mode"],
                "interactive_p99_ttft_ms": report["tenants"]["interactive"]["ttft"]["p99_ms"],
                "interactive_p99_itl_ms": report["tenants"]["interactive"]["itl"]["p99_ms"],
                "memory_slope_mib_per_min": report["memory_leak_analysis"]["slope_mib_per_min"],
                "faults_contained": (
                    f"{report['fault_containment']['faults_contained']}/"
                    f"{report['fault_containment']['faults_injected']}"
                ),
                "payload_sha256": report["signature"]["payload_sha256"],
                "out_json": str(out_json),
                "out_md": str(out_md),
            },
            sort_keys=True,
        )
    )
    return 0 if report["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
