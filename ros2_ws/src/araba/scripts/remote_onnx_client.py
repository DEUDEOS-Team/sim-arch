#!/usr/bin/env python3
"""Persistent TCP client for offloading ONNX inference to a host NPU/GPU server."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import threading
import time
from typing import Any

import numpy as np

_LEN_STRUCT = struct.Struct("!I")
_MAX_HEADER_BYTES = 1024 * 1024  # 1 MiB


def short_provider_tag(provider: str) -> str:
    """Map an ORT ExecutionProvider name to a short HUD/log tag."""
    p = str(provider or "")
    if "CoreML" in p:
        return "NPU:CoreML"
    if "CUDA" in p:
        return "NPU:CUDA"
    if "Dml" in p:
        return "NPU:DML"
    if "OpenVINO" in p:
        return "NPU:OpenVINO"
    if "CPU" in p:
        return "HOST:CPU"
    return f"NPU:{p}" if p else "NPU"


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes from socket or raise EOFError."""
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    pos = 0
    while pos < n:
        got = sock.recv_into(view[pos:], n - pos)
        if got == 0:
            raise EOFError("Connection closed by server")
        pos += got
    return bytes(buf)


class RemoteOnnxClient:
    """Thread-safe persistent TCP client speaking the mac_npu_server protocol."""

    def __init__(
        self,
        host: str,
        port: int = 5555,
        model: str = "lane",
        timeout_s: float = 2.0,
        out_fp16: bool = False,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.model = str(model)
        self.timeout_s = float(timeout_s)
        self.out_fp16 = bool(out_fp16)
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self._sock = sock
        return sock

    def _close_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def close(self) -> None:
        """Close the underlying TCP socket."""
        with self._lock:
            self._close_locked()

    def _exchange_once(
        self, header: dict[str, Any], payload: bytes = b""
    ) -> tuple[dict[str, Any], bytes]:
        sock = self._sock if self._sock is not None else self._connect()
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        prefix = _LEN_STRUCT.pack(len(hdr_bytes))
        if payload:
            sock.sendall(prefix + hdr_bytes + payload)
        else:
            sock.sendall(prefix + hdr_bytes)

        raw_len = _recv_exact(sock, _LEN_STRUCT.size)
        (resp_hdr_len,) = _LEN_STRUCT.unpack(raw_len)
        if resp_hdr_len == 0 or resp_hdr_len > _MAX_HEADER_BYTES:
            raise ValueError(f"Invalid server response header length: {resp_hdr_len}")
        resp_hdr = json.loads(_recv_exact(sock, resp_hdr_len).decode("utf-8"))
        outputs_meta = resp_hdr.get("outputs")
        if isinstance(outputs_meta, list):
            total_bytes = sum(int(m["nbytes"]) for m in outputs_meta)
        else:
            total_bytes = int(resp_hdr.get("nbytes", 0))
        resp_payload = _recv_exact(sock, total_bytes) if total_bytes > 0 else b""
        return resp_hdr, resp_payload

    def _request(
        self, header: dict[str, Any], payload: bytes = b""
    ) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            had_conn = self._sock is not None
            try:
                return self._exchange_once(header, payload)
            except (OSError, EOFError, BrokenPipeError):
                self._close_locked()
                if not had_conn:
                    raise
                return self._exchange_once(header, payload)

    def ping(self) -> dict[str, Any]:
        """Ping the server and return model/provider metadata."""
        resp, _ = self._request({"op": "ping", "nbytes": 0})
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "ping failed"))
        return resp

    def infer_rgb_u8(
        self, rgb_u8: np.ndarray, model: str | None = None
    ) -> tuple[list[np.ndarray], float, str]:
        """Send an RGB uint8 (H, W, 3) frame and return (float32_outputs, infer_ms, provider)."""
        arr = np.asarray(rgb_u8, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB image, got shape={arr.shape}")
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        raw_bytes = arr.tobytes()
        req = {
            "op": "infer_rgb_u8",
            "model": model or self.model,
            "shape": [int(arr.shape[0]), int(arr.shape[1]), 3],
            "nbytes": len(raw_bytes),
            "out_fp16": self.out_fp16,
        }
        resp, payload = self._request(req, raw_bytes)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "remote inference failed"))

        outputs: list[np.ndarray] = []
        offset = 0
        for meta in resp.get("outputs", []):
            nbytes = int(meta["nbytes"])
            shape = tuple(int(d) for d in meta["shape"])
            dtype = np.dtype(meta["dtype"])
            chunk = payload[offset : offset + nbytes]
            if len(chunk) != nbytes:
                raise EOFError("Truncated output tensor payload")
            out = np.frombuffer(chunk, dtype=dtype).reshape(shape)
            outputs.append(out.astype(np.float32) if dtype != np.float32 else out.copy())
            offset += nbytes

        return outputs, float(resp.get("infer_ms", 0.0)), str(resp.get("provider", ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test/benchmark DEOS Remote ONNX NPU client")
    parser.add_argument("--host", default="192.168.83.1", help="Host NPU server IP")
    parser.add_argument("--port", type=int, default=5555, help="Host NPU server port")
    parser.add_argument("--model", default="lane", help="Model name on server (lane / det)")
    parser.add_argument("--bench", action="store_true", help="Run 10-frame latency benchmark")
    parser.add_argument("--fp16", action="store_true", help="Request float16 output transfer")
    parser.add_argument("--timeout", type=float, default=2.0, help="Socket timeout (s)")
    args = parser.parse_args(argv)

    client = RemoteOnnxClient(
        host=args.host,
        port=args.port,
        model=args.model,
        timeout_s=args.timeout,
        out_fp16=args.fp16,
    )
    try:
        info = client.ping()
        print(f"Ping OK ({args.host}:{args.port}): {json.dumps(info, ensure_ascii=False)}")
        if args.bench:
            rng = np.random.default_rng(0)
            frame = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)
            # Warmup 1
            outs, srv_ms, prov = client.infer_rgb_u8(frame)
            rtts = []
            srvs = []
            for _ in range(10):
                t0 = time.perf_counter()
                outs, srv_ms, prov = client.infer_rgb_u8(frame)
                rtts.append((time.perf_counter() - t0) * 1000.0)
                srvs.append(srv_ms)
            print(
                f"Model='{args.model}' provider={prov} ({short_provider_tag(prov)}) | "
                f"server median={np.median(srvs):.2f} ms | "
                f"total RTT median={np.median(rtts):.2f} ms (min={np.min(rtts):.2f}, max={np.max(rtts):.2f}) | "
                f"shapes={[list(o.shape) for o in outs]}"
            )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
