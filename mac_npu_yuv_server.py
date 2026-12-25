#!/usr/bin/env python3
"""Mac/PC host ONNX NPU/GPU server with pure YUV420p (I420) + RGB uint8 input and compact output.

Zero Pillow / OpenCV dependency on the host: accepts BT.601 limited-range planar
YUV420p (I420, 614,400 bytes at 640x640) or C-contiguous (640, 640, 3) uint8 RGB
frames directly over persistent TCP and returns compact NMS boxes + zlib masks
(or raw float32/float16 ONNX tensors via infer_yuv_i420 / infer_rgb_u8).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import socket
import struct
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

_LEN_STRUCT = struct.Struct("!I")
_MAX_HEADER_BYTES = 1024 * 1024        # 1 MiB
_MAX_PAYLOAD_BYTES = 16 * 1024 * 1024  # 16 MiB
_Y_LUT = (np.arange(256, dtype=np.float32) - np.float32(16.0)) * np.float32(1.16438356 / 255.0)
_UV_OFFSET = np.arange(256, dtype=np.float32) - np.float32(128.0)

_AUTO_PROVIDER_ORDER = (
    "CoreMLExecutionProvider",
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
)
_PROVIDER_FLAGS = {
    "coreml": "CoreMLExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "cpu": "CPUExecutionProvider",
}
_COREML_COMPUTE_UNITS_MAP = {
    "ALL": "ALL",
    "CPU_AND_GPU": "CPUAndGPU",
    "CPU_AND_NE": "CPUAndNeuralEngine",
    "CPU_ONLY": "CPUOnly",
    "CPUAndGPU": "CPUAndGPU",
    "CPUAndNeuralEngine": "CPUAndNeuralEngine",
    "CPUOnly": "CPUOnly",
}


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
            raise EOFError("Connection closed by peer")
        pos += got
    return bytes(buf)


def _send_all_buffers(sock: socket.socket, buffers: list[bytes | memoryview]) -> None:
    """Send multiple buffers via scatter-gather sendmsg without concatenating large payloads."""
    total = sum(len(b) for b in buffers)
    if total == 0:
        return
    sendmsg = getattr(sock, "sendmsg", None)
    if sendmsg is None:
        sock.sendall(b"".join(bytes(b) for b in buffers))
        return
    try:
        sent = sendmsg(buffers)
    except AttributeError:
        sock.sendall(b"".join(bytes(b) for b in buffers))
        return
    except OSError as exc:
        if isinstance(exc, (TimeoutError, BrokenPipeError, ConnectionResetError)):
            raise
        if exc.errno is None or exc.errno in (
            errno.ENOSYS,
            errno.EOPNOTSUPP,
            errno.ENOTSOCK,
            errno.EINVAL,
        ):
            sock.sendall(b"".join(bytes(b) for b in buffers))
            return
        raise
    if sent == total:
        return
    if sent <= 0:
        raise BrokenPipeError("Socket connection broken during sendmsg")
    views = [memoryview(b) for b in buffers if len(b) > 0]
    idx = 0
    rem = sent
    while idx < len(views) and rem >= len(views[idx]):
        rem -= len(views[idx])
        idx += 1
    if idx < len(views) and rem > 0:
        views[idx] = views[idx][rem:]
    while idx < len(views):
        sent = sendmsg(views[idx:])
        if sent <= 0:
            raise BrokenPipeError("Socket connection broken during sendmsg")
        rem = sent
        while idx < len(views) and rem >= len(views[idx]):
            rem -= len(views[idx])
            idx += 1
        if idx < len(views) and rem > 0:
            views[idx] = views[idx][rem:]


def _send_message(sock: socket.socket, header: dict[str, Any], payload: bytes | memoryview = b"") -> None:
    """Send framed binary message: 4B uint32BE header_len + JSON + payload."""
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = _LEN_STRUCT.pack(len(hdr_bytes))
    if payload:
        _send_all_buffers(sock, [prefix, hdr_bytes, payload])
    else:
        sock.sendall(prefix + hdr_bytes)


def _recv_message(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    """Receive one framed binary message, enforcing header and payload size caps."""
    raw_len = _recv_exact(sock, _LEN_STRUCT.size)
    (hdr_len,) = _LEN_STRUCT.unpack(raw_len)
    if hdr_len == 0 or hdr_len > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid header length: {hdr_len}")
    hdr_bytes = _recv_exact(sock, hdr_len)
    header = json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Header must be a JSON object")
    nbytes = int(header.get("nbytes", 0))
    if nbytes < 0 or nbytes > _MAX_PAYLOAD_BYTES:
        raise ValueError(f"Payload size out of bounds: {nbytes} (max {_MAX_PAYLOAD_BYTES})")
    payload = _recv_exact(sock, nbytes) if nbytes else b""
    return header, payload


def _parse_yuv_i420_payload(header: dict[str, Any], payload: bytes) -> tuple[bytes, int, int]:
    """Validate an I420 planar YUV420p payload and return (payload, h, w)."""
    yuv_format = header.get("yuv_format", "i420")
    if yuv_format != "i420":
        raise ValueError(f"unsupported yuv_format: {yuv_format!r}")
    shape = header.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError(f"invalid YUV shape: {shape!r}")
    raw_h, raw_w = shape[0], shape[1]
    if isinstance(raw_h, bool) or isinstance(raw_w, bool) or not isinstance(raw_h, int) or not isinstance(raw_w, int):
        raise ValueError(f"YUV dimensions must be ints: {shape!r}")
    h, w = raw_h, raw_w
    if h <= 0 or w <= 0 or (h % 2) != 0 or (w % 2) != 0:
        raise ValueError(f"invalid YUV dimensions (need positive even ints): {shape!r}")
    expected = (h * w * 3) // 2
    if len(payload) != expected:
        raise ValueError(f"YUV payload size mismatch: got {len(payload)}, expected {expected}")
    return payload, h, w


def _i420_to_nchw_f32(payload: bytes, h: int, w: int) -> np.ndarray:
    """Decode BT.601 limited-range I420 bytes directly into C-contiguous (1, 3, h, w) float32 in [0, 1]."""
    buf = np.frombuffer(payload, dtype=np.uint8)
    y_sz = h * w
    hh, hw = h // 2, w // 2
    uv_sz = hh * hw
    y_u8 = buf[:y_sz].reshape((h, w))
    u_u8 = buf[y_sz : y_sz + uv_sz].reshape((hh, hw))
    v_u8 = buf[y_sz + uv_sz : y_sz + 2 * uv_sz].reshape((hh, hw))
    u_c = _UV_OFFSET[u_u8]
    v_c = _UV_OFFSET[v_u8]
    r_ch = (np.float32(1.59602678 / 255.0) * v_c)[:, None, :, None]
    g_ch = (
        np.float32(-0.39176229 / 255.0) * u_c
        - np.float32(0.81296765 / 255.0) * v_c
    )[:, None, :, None]
    b_ch = (np.float32(2.01723214 / 255.0) * u_c)[:, None, :, None]
    c_4d = _Y_LUT[y_u8].reshape((hh, 2, hw, 2))
    out = np.empty((1, 3, h, w), dtype=np.float32)
    out_4d = out.reshape((3, hh, 2, hw, 2))
    np.add(c_4d, r_ch, out=out_4d[0])
    np.clip(out_4d[0], 0.0, 1.0, out=out_4d[0])
    np.add(c_4d, g_ch, out=out_4d[1])
    np.clip(out_4d[1], 0.0, 1.0, out=out_4d[1])
    np.add(c_4d, b_ch, out=out_4d[2])
    np.clip(out_4d[2], 0.0, 1.0, out=out_4d[2])
    return out


def _parse_rgb_payload(header: dict[str, Any], payload: bytes) -> np.ndarray:
    """Validate and reshape a raw (H, W, 3) uint8 RGB payload without copying."""
    shape = header.get("shape")
    if not isinstance(shape, list) or len(shape) != 3:
        raise ValueError(f"invalid RGB shape: {shape!r}")
    h, w, c = int(shape[0]), int(shape[1]), int(shape[2])
    if h <= 0 or w <= 0 or c != 3:
        raise ValueError(f"invalid RGB dimensions: {shape!r}")
    expected = h * w * c
    if len(payload) != expected:
        raise ValueError(f"payload size mismatch: got {len(payload)}, expected {expected}")
    return np.frombuffer(payload, dtype=np.uint8).reshape((h, w, c))


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Pure-NumPy greedy class-agnostic NMS over xyxy boxes."""
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


def _postprocess_lane_compact(
    outputs: list[Any],
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.45,
    max_masks: int = 16,
) -> tuple[list[list[float]], list[float], list[int], list[int], bytes]:
    """Postprocess YOLOv8-seg outputs into 640x640 boxes + zlib-compressed uint8 masks."""
    pred = np.asarray(outputs[0][0], dtype=np.float32).T
    protos = np.asarray(outputs[1][0], dtype=np.float32)

    num_masks = protos.shape[0]
    proto_h, proto_w = protos.shape[1], protos.shape[2]
    num_classes = pred.shape[1] - 4 - num_masks

    boxes_cx = pred[:, :4]
    class_probs = pred[:, 4 : 4 + num_classes]
    mask_coeffs = pred[:, -num_masks:]

    scores = np.max(class_probs, axis=1)
    class_ids = np.argmax(class_probs, axis=1)
    valid = scores > conf_thresh
    if not np.any(valid):
        return [], [], [], [0, proto_h, proto_w], b""

    boxes_cx = boxes_cx[valid]
    scores = scores[valid]
    class_ids = class_ids[valid]
    mask_coeffs = mask_coeffs[valid]

    boxes_xyxy = np.empty((len(boxes_cx), 4), dtype=np.float32)
    half_w = boxes_cx[:, 2] * 0.5
    half_h = boxes_cx[:, 3] * 0.5
    boxes_xyxy[:, 0] = boxes_cx[:, 0] - half_w
    boxes_xyxy[:, 1] = boxes_cx[:, 1] - half_h
    boxes_xyxy[:, 2] = boxes_cx[:, 0] + half_w
    boxes_xyxy[:, 3] = boxes_cx[:, 1] + half_h

    keep_all: list[int] = []
    for cls_id in np.unique(class_ids):
        c_idx = np.flatnonzero(class_ids == cls_id)
        kept_local = _nms_xyxy(boxes_xyxy[c_idx], scores[c_idx], iou_thresh)
        keep_all.extend(c_idx[kept_local].tolist())
    if not keep_all:
        return [], [], [], [0, proto_h, proto_w], b""
    keep_all.sort(key=lambda i: float(scores[i]), reverse=True)
    keep = np.asarray(keep_all, dtype=np.int64)
    if max_masks > 0 and len(keep) > max_masks:
        keep = keep[:max_masks]

    boxes_kept = boxes_xyxy[keep]
    scores_kept = scores[keep]
    class_ids_kept = class_ids[keep]
    coeffs_kept = mask_coeffs[keep]

    proto_flat = protos.reshape(num_masks, -1)
    logits = coeffs_kept @ proto_flat
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    masks_u8 = np.rint(probs * 255.0).astype(np.uint8).reshape((len(keep), proto_h, proto_w))
    compressed = zlib.compress(memoryview(masks_u8.ravel()), level=1)

    return (
        boxes_kept.tolist(),
        [float(s) for s in scores_kept],
        [int(c) for c in class_ids_kept],
        [len(keep), int(proto_h), int(proto_w)],
        compressed,
    )


def _postprocess_det_compact(
    output0: Any,
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.45,
) -> tuple[list[list[float]], list[float], list[int]]:
    """Postprocess YOLOv8 detection output into 640x640 boxes, scores, class_ids."""
    arr = np.asarray(output0, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128:
        pred = arr.T
    else:
        pred = arr

    boxes_cx = pred[:, :4]
    cls_scores = pred[:, 4:]
    scores = np.max(cls_scores, axis=1)
    class_ids = np.argmax(cls_scores, axis=1)
    valid = scores > conf_thresh
    if not np.any(valid):
        return [], [], []

    boxes_cx = boxes_cx[valid]
    scores = scores[valid]
    class_ids = class_ids[valid]

    boxes_xyxy = np.empty((len(boxes_cx), 4), dtype=np.float32)
    half_w = boxes_cx[:, 2] * 0.5
    half_h = boxes_cx[:, 3] * 0.5
    boxes_xyxy[:, 0] = boxes_cx[:, 0] - half_w
    boxes_xyxy[:, 1] = boxes_cx[:, 1] - half_h
    boxes_xyxy[:, 2] = boxes_cx[:, 0] + half_w
    boxes_xyxy[:, 3] = boxes_cx[:, 1] + half_h

    keep = _nms_xyxy(boxes_xyxy, scores, iou_thresh)
    if len(keep) == 0:
        return [], [], []
    return (
        boxes_xyxy[keep].tolist(),
        [float(s) for s in scores[keep]],
        [int(c) for c in class_ids[keep]],
    )


def _encode_raw_outputs(raw_outputs: list[Any], out_fp16: bool) -> tuple[list[dict[str, Any]], bytes]:
    """Serialize raw ONNX outputs into metadata list and contiguous payload bytes."""
    out_meta: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    for arr in raw_outputs:
        a = np.asarray(arr)
        if out_fp16 and a.dtype == np.float32:
            a = a.astype(np.float16)
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        raw = a.tobytes()
        out_meta.append({"shape": list(a.shape), "dtype": str(a.dtype), "nbytes": len(raw)})
        chunks.append(raw)
    return out_meta, b"".join(chunks)


def _build_provider_candidates(
    provider: str,
    compute_units: str,
    cache_dir: str,
) -> list[list[Any]]:
    avail = set(ort.get_available_providers())
    key = provider.lower()
    if key == "auto":
        chosen = [p for p in _AUTO_PROVIDER_ORDER if p in avail] or ["CPUExecutionProvider"]
    elif key in _PROVIDER_FLAGS:
        target = _PROVIDER_FLAGS[key]
        if target not in avail and target != "CPUExecutionProvider":
            raise RuntimeError(
                f"Requested provider '{target}' not available (available: {sorted(avail)})"
            )
        chosen = [target] if target == "CPUExecutionProvider" else [target, "CPUExecutionProvider"]
    else:
        raise ValueError(f"Unknown provider: {provider}")

    mapped_units = _COREML_COMPUTE_UNITS_MAP.get(compute_units, compute_units)
    candidates: list[list[Any]] = []
    for p in chosen:
        if p == "CoreMLExecutionProvider":
            resolved_cache = os.path.expanduser(cache_dir)
            os.makedirs(resolved_cache, exist_ok=True)
            candidates.append(
                [
                    (
                        "CoreMLExecutionProvider",
                        {
                            "ModelFormat": "MLProgram",
                            "MLComputeUnits": mapped_units,
                            "ModelCacheDirectory": resolved_cache,
                        },
                    ),
                    "CPUExecutionProvider",
                ]
            )
            candidates.append(
                [("CoreMLExecutionProvider", {"MLComputeUnits": mapped_units}), "CPUExecutionProvider"]
            )
            if mapped_units == "ALL":
                candidates.append(["CoreMLExecutionProvider", "CPUExecutionProvider"])
        elif p == "CPUExecutionProvider":
            candidates.append(["CPUExecutionProvider"])
        else:
            candidates.append([p, "CPUExecutionProvider"])
    return candidates


def _load_session(
    model_path: str,
    provider: str,
    compute_units: str,
    cache_dir: str,
    threads: int = 0,
) -> ort.InferenceSession:
    sess_opts = ort.SessionOptions()
    if threads > 0:
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    last_err: Exception | None = None
    for prov_list in _build_provider_candidates(provider, compute_units, cache_dir):
        try:
            return ort.InferenceSession(model_path, sess_options=sess_opts, providers=prov_list)
        except Exception as exc:
            last_err = exc
            names = [p if isinstance(p, str) else p[0] for p in prov_list]
            print(
                f"[yuv-server] provider candidate failed {names}: {exc}",
                file=sys.stderr,
                flush=True,
            )
    raise RuntimeError(f"Failed to load {model_path} with provider={provider}: {last_err}")


@dataclass
class LoadedModel:
    name: str
    path: str
    session: ort.InferenceSession
    input_name: str
    input_shape: list[Any]
    outputs_meta: list[dict[str, Any]]
    provider: str
    lock: threading.Lock = field(default_factory=threading.Lock)


class OnnxYuvNpuServer:
    """Persistent TCP server accepting YUV420p (I420) or RGB uint8 frames and returning compact outputs."""

    SUPPORTED_OPS = [
        "ping",
        "infer_lane_yuv",
        "infer_det_yuv",
        "infer_yuv_i420",
        "infer_lane_rgb",
        "infer_det_rgb",
        "infer_rgb_u8",
    ]

    def __init__(
        self,
        models: dict[str, str],
        host: str = "0.0.0.0",
        port: int = 5555,
        provider: str = "auto",
        compute_units: str = "ALL",
        cache_dir: str = "~/.cache/deos_coreml",
        warmup: bool = True,
        threads: int = 0,
    ) -> None:
        if not models:
            raise ValueError("At least one model must be specified")

        self.host = host
        self.port = int(port)
        self.models: dict[str, LoadedModel] = {}

        self._sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._client_socks: set[socket.socket] = set()
        self._clients_lock = threading.Lock()
        self._client_threads: list[threading.Thread] = []

        for name, path in models.items():
            resolved = os.path.abspath(os.path.expanduser(path))
            if not os.path.isfile(resolved):
                raise FileNotFoundError(f"Model '{name}' not found: {resolved}")
            session = _load_session(
                resolved,
                provider=provider,
                compute_units=compute_units,
                cache_dir=cache_dir,
                threads=threads,
            )
            inp_info = session.get_inputs()[0]
            inp_shape = [d if isinstance(d, int) else 1 for d in inp_info.shape]
            outs_meta = [
                {"name": o.name, "shape": list(o.shape), "type": o.type}
                for o in session.get_outputs()
            ]
            active_provider = session.get_providers()[0]
            entry = LoadedModel(
                name=name,
                path=resolved,
                session=session,
                input_name=inp_info.name,
                input_shape=list(inp_info.shape),
                outputs_meta=outs_meta,
                provider=active_provider,
            )
            if warmup:
                dummy = np.zeros(inp_shape, dtype=np.float32)
                t0 = time.perf_counter()
                session.run(None, {inp_info.name: dummy})
                warmup_ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"[npu-yuv] loaded '{name}' ({Path(resolved).name}) "
                    f"provider={active_provider} warmup={warmup_ms:.1f}ms",
                    flush=True,
                )
            self.models[name] = entry

    def start(self) -> None:
        if self._sock is not None:
            return
        if self.host == "0.0.0.0":
            print(
                "[npu-yuv] WARNING: bound to 0.0.0.0 (all interfaces); "
                "use --host 192.168.83.1 on shared networks.",
                flush=True,
            )
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(16)
        sock.settimeout(0.5)
        self._sock = sock
        self.port = sock.getsockname()[1]
        self._stop_event.clear()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        print(
            f"[npu-yuv] listening on {self.host}:{self.port} (yuv=i420+rgb_u8, "
            f"providers={ort.get_available_providers()})",
            flush=True,
        )

    def serve_forever(self) -> None:
        if self._sock is None:
            self.start()
        try:
            while not self._stop_event.is_set():
                self._stop_event.wait(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        with self._clients_lock:
            socks = list(self._client_socks)
            self._client_socks.clear()
        for cs in socks:
            try:
                cs.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                cs.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_event.is_set():
            try:
                conn, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                try:
                    conn.setsockopt(socket.SOL_SOCKET, opt, 1024 * 1024)
                except OSError:
                    pass
            with self._clients_lock:
                self._client_socks.add(conn)
            t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
            self._client_threads = [th for th in self._client_threads if th.is_alive()]
            self._client_threads.append(t)
            t.start()

    def _handle_client(self, conn: socket.socket, _addr: tuple[str, int]) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    header, payload = _recv_message(conn)
                except EOFError:
                    break
                except Exception as exc:
                    try:
                        _send_message(conn, {"ok": False, "error": f"bad request: {exc}"})
                    except OSError:
                        pass
                    break
                resp_hdr, resp_payload = self._dispatch(header, payload)
                _send_message(conn, resp_hdr, resp_payload)
        except OSError:
            pass
        finally:
            with self._clients_lock:
                self._client_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _resolve_model_entry(
        self, header: dict[str, Any], default_model: str
    ) -> tuple[LoadedModel | None, dict[str, Any] | None]:
        raw_model = header.get("model")
        model_name = str(default_model if raw_model is None else raw_model)
        entry = self.models.get(model_name)
        if entry is None:
            return (
                None,
                {
                    "ok": False,
                    "error": f"unknown model '{model_name}' (loaded: {sorted(self.models)})",
                },
            )
        return entry, None

    def _run_yuv_i420(
        self, entry: LoadedModel, payload: bytes, h: int, w: int
    ) -> tuple[list[Any], float, float]:
        t_dec = time.perf_counter()
        inp = _i420_to_nchw_f32(payload, h, w)
        decode_ms = (time.perf_counter() - t_dec) * 1000.0
        t0 = time.perf_counter()
        with entry.lock:
            raw_outputs = entry.session.run(None, {entry.input_name: inp})
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return raw_outputs, infer_ms, decode_ms

    def _resolve_entry_and_yuv(
        self, header: dict[str, Any], payload: bytes, default_model: str
    ) -> tuple[LoadedModel | None, bytes | None, int, int, dict[str, Any] | None]:
        entry, err = self._resolve_model_entry(header, default_model)
        if err is not None or entry is None:
            return None, None, 0, 0, err
        try:
            yuv_bytes, h, w = _parse_yuv_i420_payload(header, payload)
        except Exception as exc:
            return None, None, 0, 0, {"ok": False, "error": str(exc)}
        return entry, yuv_bytes, h, w, None

    def _run_rgb_u8(self, entry: LoadedModel, rgb_u8: np.ndarray) -> tuple[list[Any], float]:
        img_f32 = rgb_u8.astype(np.float32) / np.float32(255.0)
        inp = np.ascontiguousarray(np.expand_dims(np.transpose(img_f32, (2, 0, 1)), axis=0))
        t0 = time.perf_counter()
        with entry.lock:
            raw_outputs = entry.session.run(None, {entry.input_name: inp})
        return raw_outputs, (time.perf_counter() - t0) * 1000.0

    def _resolve_entry_and_rgb(
        self, header: dict[str, Any], payload: bytes, default_model: str
    ) -> tuple[LoadedModel | None, np.ndarray | None, dict[str, Any] | None]:
        entry, err = self._resolve_model_entry(header, default_model)
        if err is not None or entry is None:
            return None, None, err
        try:
            rgb = _parse_rgb_payload(header, payload)
        except Exception as exc:
            return None, None, {"ok": False, "error": str(exc)}
        return entry, rgb, None

    def _build_lane_compact_response(
        self,
        header: dict[str, Any],
        entry: LoadedModel,
        raw_outputs: list[Any],
        infer_ms: float,
        img_size: list[int],
        decode_ms: float | None = None,
        yuv_format: str | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        conf_thresh = float(header.get("conf_thresh", 0.40))
        iou_thresh = float(header.get("iou_thresh", 0.45))
        max_masks = int(header.get("max_masks", 16))

        t_post = time.perf_counter()
        bboxes, scores, class_ids, mask_shape, compressed = _postprocess_lane_compact(
            raw_outputs, conf_thresh=conf_thresh, iou_thresh=iou_thresh, max_masks=max_masks
        )
        post_ms = (time.perf_counter() - t_post) * 1000.0

        resp: dict[str, Any] = {
            "ok": True,
            "provider": entry.provider,
            "infer_ms": round(infer_ms, 3),
        }
        if decode_ms is not None:
            resp["decode_ms"] = round(decode_ms, 3)
        resp["post_ms"] = round(post_ms, 3)
        resp["img_size"] = img_size
        if yuv_format is not None:
            resp["yuv_format"] = yuv_format
        resp.update(
            {
                "bboxes_640": bboxes,
                "scores": scores,
                "class_ids": class_ids,
                "mask_shape": mask_shape,
                "mask_encoding": "zlib_u8",
                "nbytes": len(compressed),
            }
        )
        return resp, compressed

    def _build_det_compact_response(
        self,
        header: dict[str, Any],
        entry: LoadedModel,
        raw_outputs: list[Any],
        infer_ms: float,
        decode_ms: float | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        conf_thresh = float(header.get("conf_thresh", 0.40))
        iou_thresh = float(header.get("iou_thresh", 0.45))

        t_post = time.perf_counter()
        bboxes, scores, class_ids = _postprocess_det_compact(
            raw_outputs[0], conf_thresh=conf_thresh, iou_thresh=iou_thresh
        )
        post_ms = (time.perf_counter() - t_post) * 1000.0

        resp: dict[str, Any] = {
            "ok": True,
            "provider": entry.provider,
            "infer_ms": round(infer_ms, 3),
        }
        if decode_ms is not None:
            resp["decode_ms"] = round(decode_ms, 3)
        resp.update(
            {
                "post_ms": round(post_ms, 3),
                "bboxes_640": bboxes,
                "scores": scores,
                "class_ids": class_ids,
                "nbytes": 0,
            }
        )
        return resp, b""

    def _dispatch(self, header: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        op = header.get("op")
        if op not in self.SUPPORTED_OPS:
            return ({"ok": False, "error": f"unsupported op: {op!r}"}, b"")

        if op == "ping":
            return (
                {
                    "ok": True,
                    "ops": self.SUPPORTED_OPS,
                    "models": {
                        name: {
                            "provider": m.provider,
                            "input_name": m.input_name,
                            "input_shape": m.input_shape,
                            "outputs": m.outputs_meta,
                        }
                        for name, m in self.models.items()
                    },
                },
                b"",
            )

        if op == "infer_lane_yuv":
            entry, yuv_bytes, h, w, err = self._resolve_entry_and_yuv(header, payload, "lane")
            if err is not None or entry is None or yuv_bytes is None:
                return err or {"ok": False, "error": "invalid request"}, b""
            raw_outputs, infer_ms, decode_ms = self._run_yuv_i420(entry, yuv_bytes, h, w)
            return self._build_lane_compact_response(
                header,
                entry,
                raw_outputs,
                infer_ms,
                img_size=[int(h), int(w)],
                decode_ms=decode_ms,
                yuv_format="i420",
            )

        if op == "infer_det_yuv":
            entry, yuv_bytes, h, w, err = self._resolve_entry_and_yuv(header, payload, "det")
            if err is not None or entry is None or yuv_bytes is None:
                return err or {"ok": False, "error": "invalid request"}, b""
            raw_outputs, infer_ms, decode_ms = self._run_yuv_i420(entry, yuv_bytes, h, w)
            return self._build_det_compact_response(
                header,
                entry,
                raw_outputs,
                infer_ms,
                decode_ms=decode_ms,
            )

        if op == "infer_yuv_i420":
            entry, yuv_bytes, h, w, err = self._resolve_entry_and_yuv(header, payload, "")
            if err is not None or entry is None or yuv_bytes is None:
                return err or {"ok": False, "error": "invalid request"}, b""
            raw_outputs, infer_ms, decode_ms = self._run_yuv_i420(entry, yuv_bytes, h, w)
            out_fp16 = bool(header.get("out_fp16", False))
            out_meta, raw_blob = _encode_raw_outputs(raw_outputs, out_fp16=out_fp16)
            return (
                {
                    "ok": True,
                    "provider": entry.provider,
                    "infer_ms": round(infer_ms, 3),
                    "decode_ms": round(decode_ms, 3),
                    "outputs": out_meta,
                },
                raw_blob,
            )

        if op == "infer_lane_rgb":
            entry, rgb, err = self._resolve_entry_and_rgb(header, payload, "lane")
            if err is not None or entry is None or rgb is None:
                return err or {"ok": False, "error": "invalid request"}, b""
            raw_outputs, infer_ms = self._run_rgb_u8(entry, rgb)
            return self._build_lane_compact_response(
                header,
                entry,
                raw_outputs,
                infer_ms,
                img_size=[int(rgb.shape[0]), int(rgb.shape[1])],
            )

        if op == "infer_det_rgb":
            entry, rgb, err = self._resolve_entry_and_rgb(header, payload, "det")
            if err is not None or entry is None or rgb is None:
                return err or {"ok": False, "error": "invalid request"}, b""
            raw_outputs, infer_ms = self._run_rgb_u8(entry, rgb)
            return self._build_det_compact_response(header, entry, raw_outputs, infer_ms)

        if op == "infer_rgb_u8":
            entry, rgb, err = self._resolve_entry_and_rgb(header, payload, "")
            if err is not None or entry is None or rgb is None:
                return err or {"ok": False, "error": "invalid request"}, b""
            raw_outputs, infer_ms = self._run_rgb_u8(entry, rgb)
            out_fp16 = bool(header.get("out_fp16", False))
            out_meta, raw_blob = _encode_raw_outputs(raw_outputs, out_fp16=out_fp16)
            return (
                {
                    "ok": True,
                    "provider": entry.provider,
                    "infer_ms": round(infer_ms, 3),
                    "outputs": out_meta,
                },
                raw_blob,
            )

        return ({"ok": False, "error": f"unsupported op: {op!r}"}, b"")


def resolve_models(models_dir: str | None, lane_path: str | None, det_path: str | None) -> dict[str, str]:
    models: dict[str, str] = {}
    if models_dir:
        base = Path(os.path.expanduser(models_dir))
        for name, fname in (("lane", "model.onnx"), ("det", "detection.onnx"), ("lane_seg", "lane_seg.onnx")):
            cand = base / fname
            if cand.is_file():
                models[name] = str(cand)
    if lane_path:
        models["lane"] = lane_path
    if det_path:
        models["det"] = det_path
    return models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DEOS Pure YUV420p (I420) Host NPU/GPU Offload Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind IP (recommend 192.168.83.1)")
    parser.add_argument("--port", type=int, default=5555, help="Bind port (default: 5555)")
    parser.add_argument("--models-dir", default=None, help="Directory containing ONNX models")
    parser.add_argument("--lane", default=None, help="Explicit path for lane model")
    parser.add_argument("--det", default=None, help="Explicit path for det model")
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "coreml", "cuda", "dml", "openvino", "cpu"],
    )
    parser.add_argument(
        "--compute-units",
        default="ALL",
        choices=["ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"],
    )
    parser.add_argument("--cache-dir", default="~/.cache/deos_coreml")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)

    models = resolve_models(args.models_dir, args.lane, args.det)
    if not models:
        parser.error("Provide --models-dir and/or --lane / --det")

    server = OnnxYuvNpuServer(
        models=models,
        host=args.host,
        port=args.port,
        provider=args.provider,
        compute_units=args.compute_units,
        cache_dir=args.cache_dir,
        warmup=not args.no_warmup,
        threads=args.threads,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
