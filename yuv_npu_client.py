#!/usr/bin/env python3
"""Persistent TCP client for pure YUV420p (I420, 614,400 B) Mac/PC NPU offload."""

from __future__ import annotations

import argparse
import errno
import json
import math
import socket
import struct
import sys
import threading
import time
import zlib
from typing import Any

import cv2
import numpy as np

_LEN_STRUCT = struct.Struct("!I")
_MAX_HEADER_BYTES = 1024 * 1024


def short_provider_tag(provider: str, prefix: str = "NPU-YUV") -> str:
    p = str(provider or "")
    if "CoreML" in p:
        return f"{prefix}:CoreML"
    if "CUDA" in p:
        return f"{prefix}:CUDA"
    if "Dml" in p:
        return f"{prefix}:DML"
    if "OpenVINO" in p:
        return f"{prefix}:OpenVINO"
    if "CPU" in p:
        if "-" in prefix:
            return f"HOST-{prefix.split('-', 1)[-1]}:CPU"
        return "HOST:CPU"
    return f"{prefix}:{p}" if p else prefix


def _recv_exact(sock: socket.socket, n: int) -> bytes:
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


def _send_all_buffers(sock: socket.socket, buffers: list[bytes]) -> None:
    """Send multiple buffers via scatter-gather sendmsg without concatenating large payloads."""
    total = sum(len(b) for b in buffers)
    if total == 0:
        return

    sendmsg = getattr(sock, "sendmsg", None)
    if sendmsg is None:
        sock.sendall(b"".join(buffers))
        return

    try:
        sent = sendmsg(buffers)
    except AttributeError:
        sock.sendall(b"".join(buffers))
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
            sock.sendall(b"".join(buffers))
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


def _prepare_yuv_i420_640(
    bgr_frame: np.ndarray, input_encoding: str = "bgr8"
) -> bytes:
    """Resize BGR/RGB frame to 640x640 if needed and encode planar YUV420p (I420, 614,400 bytes)."""
    enc = str(input_encoding or "bgr8").lower()
    if enc not in ("bgr8", "rgb8"):
        raise ValueError(f"Unsupported input_encoding: {input_encoding!r} (expected 'bgr8' or 'rgb8')")
    if bgr_frame.shape[0] != 640 or bgr_frame.shape[1] != 640:
        frame_640 = cv2.resize(bgr_frame, (640, 640), interpolation=cv2.INTER_LINEAR)
    else:
        frame_640 = bgr_frame
    code = cv2.COLOR_RGB2YUV_I420 if enc == "rgb8" else cv2.COLOR_BGR2YUV_I420
    yuv = cv2.cvtColor(frame_640, code)
    if not yuv.flags["C_CONTIGUOUS"] or yuv.dtype != np.uint8:
        yuv = np.ascontiguousarray(yuv, dtype=np.uint8)
    return yuv.tobytes()


def _prepare_rgb_640(
    bgr_frame: np.ndarray, input_encoding: str = "bgr8"
) -> tuple[np.ndarray, bytes]:
    enc = str(input_encoding or "bgr8").lower()
    if enc not in ("bgr8", "rgb8"):
        raise ValueError(f"Unsupported input_encoding: {input_encoding!r} (expected 'bgr8' or 'rgb8')")
    if bgr_frame.shape[0] != 640 or bgr_frame.shape[1] != 640:
        frame_640 = cv2.resize(bgr_frame, (640, 640), interpolation=cv2.INTER_LINEAR)
    else:
        frame_640 = bgr_frame
    if enc == "rgb8":
        rgb = frame_640
    else:
        rgb = cv2.cvtColor(frame_640, cv2.COLOR_BGR2RGB)
    if not rgb.flags["C_CONTIGUOUS"] or rgb.dtype != np.uint8:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    return rgb, rgb.tobytes()


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    x1 = boxes[:, 0].astype(np.float32)
    y1 = boxes[:, 1].astype(np.float32)
    x2 = boxes[:, 2].astype(np.float32)
    y2 = boxes[:, 3].astype(np.float32)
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


def _apply_nms(
    bboxes: np.ndarray,
    scores: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
    legacy_cv2_nms: bool,
) -> np.ndarray:
    if len(bboxes) == 0:
        return np.empty(0, dtype=np.int64)
    if legacy_cv2_nms:
        idx = cv2.dnn.NMSBoxes(
            bboxes.tolist(),
            [float(s) for s in scores],
            float(conf_thresh),
            float(iou_thresh),
        )
        return np.asarray(idx, dtype=np.int64).flatten() if len(idx) > 0 else np.empty(0, dtype=np.int64)
    return _nms_xyxy(bboxes, scores, float(iou_thresh))


def _decode_raw_lane(
    outputs: list[np.ndarray],
    orig_w: int,
    orig_h: int,
    conf_thresh: float,
    iou_thresh: float,
    max_masks: int,
    legacy_cv2_nms: bool,
) -> tuple[Any, Any, list[np.ndarray], Any]:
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
        return [], [], [], []

    boxes_cx = boxes_cx[valid]
    scores = scores[valid]
    class_ids = class_ids[valid]
    mask_coeffs = mask_coeffs[valid]

    x1 = (boxes_cx[:, 0] - boxes_cx[:, 2] * 0.5) * (float(orig_w) / 640.0)
    y1 = (boxes_cx[:, 1] - boxes_cx[:, 3] * 0.5) * (float(orig_h) / 640.0)
    x2 = (boxes_cx[:, 0] + boxes_cx[:, 2] * 0.5) * (float(orig_w) / 640.0)
    y2 = (boxes_cx[:, 1] + boxes_cx[:, 3] * 0.5) * (float(orig_h) / 640.0)
    bboxes = np.stack([x1, y1, x2, y2], axis=1).astype(int)

    keep = _apply_nms(bboxes, scores, conf_thresh, iou_thresh, legacy_cv2_nms=legacy_cv2_nms)
    if len(keep) == 0:
        return [], [], [], []
    if max_masks > 0 and len(keep) > max_masks:
        keep = keep[:max_masks]

    bboxes = bboxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]
    mask_coeffs = mask_coeffs[keep]

    proto_flat = protos.reshape(num_masks, -1)
    masks: list[np.ndarray] = []
    for coeff in mask_coeffs:
        logits = (coeff @ proto_flat).reshape(proto_h, proto_w)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        resized = cv2.resize(probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        masks.append(resized > 0.5)

    return bboxes, scores, masks, class_ids


def _decode_raw_det(
    output0: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_left: float,
    pad_top: float,
    conf_thresh: float,
    iou_thresh: float,
) -> tuple[Any, Any, Any]:
    arr = np.asarray(output0, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    pred = arr.T if (arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128) else arr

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

    inv_s = 1.0 / max(float(scale), 1e-9)
    half_w = boxes_cx[:, 2] * 0.5
    half_h = boxes_cx[:, 3] * 0.5
    x1 = np.clip((boxes_cx[:, 0] - half_w - pad_left) * inv_s, 0, orig_w).astype(int)
    y1 = np.clip((boxes_cx[:, 1] - half_h - pad_top) * inv_s, 0, orig_h).astype(int)
    x2 = np.clip((boxes_cx[:, 0] + half_w - pad_left) * inv_s, 0, orig_w).astype(int)
    y2 = np.clip((boxes_cx[:, 1] + half_h - pad_top) * inv_s, 0, orig_h).astype(int)
    bboxes = np.stack([x1, y1, x2, y2], axis=1)

    keep = _apply_nms(bboxes, scores, conf_thresh, iou_thresh, legacy_cv2_nms=False)
    if len(keep) == 0:
        return [], [], []
    return bboxes[keep], scores[keep], class_ids[keep]


def _decode_raw_tensor_payload(resp: dict[str, Any], payload: bytes) -> list[np.ndarray]:
    """Unpack concatenated raw float32/float16 ONNX output tensors."""
    outputs: list[np.ndarray] = []
    offset = 0
    for meta in resp.get("outputs", []):
        nbytes = int(meta["nbytes"])
        shape = tuple(int(d) for d in meta["shape"])
        dtype = np.dtype(meta["dtype"])
        chunk = payload[offset : offset + nbytes]
        out = np.frombuffer(chunk, dtype=dtype).reshape(shape)
        outputs.append(out.astype(np.float32) if dtype != np.float32 else out.copy())
        offset += nbytes
    return outputs


def resize_proto_mask_band(
    proto_u8: np.ndarray, orig_w: int, orig_h: int, r0: int, r1: int
) -> np.ndarray:
    """Bit-exact INTER_LINEAR resize of uint8 proto mask on row band [r0:r1], thresholded > 127 to uint8 0/1."""
    if r1 <= r0:
        return np.empty((0, orig_w), dtype=np.uint8)
    ph = int(proto_u8.shape[0])
    g = math.gcd(orig_h, ph)
    sd = orig_h // g
    ss = ph // g
    halo = 1 if ss >= 2 else 2
    k0 = max(0, (r0 // sd) - halo)
    k1 = min(g, ((r1 + sd - 1) // sd) + halo)
    r0_a = k0 * sd
    r1_a = k1 * sd
    sy0 = k0 * ss
    sy1 = k1 * ss
    if sy0 == 0 and sy1 == ph:
        if proto_u8.size == 0 or int(proto_u8.max()) <= 127:
            return np.zeros((r1 - r0, orig_w), dtype=np.uint8)
        resized = cv2.resize(proto_u8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        band = resized[r0:r1, :]
    else:
        src = proto_u8[sy0:sy1, :]
        if src.size == 0 or int(src.max()) <= 127:
            return np.zeros((r1 - r0, orig_w), dtype=np.uint8)
        resized = cv2.resize(src, (orig_w, r1_a - r0_a), interpolation=cv2.INTER_LINEAR)
        band = resized[r0 - r0_a : r1 - r0_a, :]
    _, bin_u8 = cv2.threshold(band, 127, 1, cv2.THRESH_BINARY)
    return bin_u8


def _decode_compact_lane_response(
    resp: dict[str, Any],
    payload: bytes,
    orig_w: int,
    orig_h: int,
    conf_thresh: float,
    iou_thresh: float,
    legacy_cv2_nms: bool,
    mode: str,
    req_bytes: int,
    resp_bytes: int,
    raw_proto_masks: bool = False,
) -> tuple[Any, Any, list[np.ndarray], Any, dict[str, Any]]:
    meta = {
        "provider": str(resp.get("provider", "")),
        "infer_ms": float(resp.get("infer_ms", 0.0)),
        "decode_ms": float(resp.get("decode_ms", 0.0)),
        "post_ms": float(resp.get("post_ms", 0.0)),
        "req_bytes": req_bytes,
        "resp_bytes": resp_bytes,
        "mode": mode,
        "masks_encoding": "proto_u8" if raw_proto_masks else "full_bool",
    }
    bboxes_640 = resp.get("bboxes_640", [])
    if not bboxes_640:
        return [], [], [], [], meta

    b = np.asarray(bboxes_640, dtype=np.float32)
    sx = float(orig_w) / 640.0
    sy = float(orig_h) / 640.0
    b[:, 0] *= sx
    b[:, 2] *= sx
    b[:, 1] *= sy
    b[:, 3] *= sy
    bboxes = b.astype(int)
    scores = np.asarray(resp.get("scores", []), dtype=np.float32)
    class_ids = np.asarray(resp.get("class_ids", []), dtype=int)

    if legacy_cv2_nms and len(bboxes) > 0:
        keep_idx = _apply_nms(bboxes, scores, conf_thresh, iou_thresh, legacy_cv2_nms=True)
        if len(keep_idx) == 0:
            return [], [], [], [], meta
        bboxes = bboxes[keep_idx]
        scores = scores[keep_idx]
        class_ids = class_ids[keep_idx]
    else:
        keep_idx = np.arange(len(bboxes), dtype=int)

    mask_shape = tuple(int(d) for d in resp.get("mask_shape", [0, 160, 160]))
    k, proto_h, proto_w = mask_shape
    masks: list[np.ndarray] = []
    if k > 0 and payload:
        raw_u8 = zlib.decompress(payload)
        arr_u8 = np.frombuffer(raw_u8, dtype=np.uint8).reshape((k, proto_h, proto_w))
        if raw_proto_masks:
            for i in keep_idx:
                idx_i = int(i)
                if 0 <= idx_i < k:
                    masks.append(arr_u8[idx_i])
        else:
            for i in keep_idx:
                idx_i = int(i)
                if 0 <= idx_i < k:
                    resized = cv2.resize(
                        arr_u8[idx_i], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
                    )
                    masks.append(resized > 127)
    return bboxes, scores, masks, class_ids, meta


def _decode_compact_det_response(
    resp: dict[str, Any],
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_left: float,
    pad_top: float,
    mode: str,
    req_bytes: int,
    resp_bytes: int,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    meta = {
        "provider": str(resp.get("provider", "")),
        "infer_ms": float(resp.get("infer_ms", 0.0)),
        "decode_ms": float(resp.get("decode_ms", 0.0)),
        "post_ms": float(resp.get("post_ms", 0.0)),
        "req_bytes": req_bytes,
        "resp_bytes": resp_bytes,
        "mode": mode,
    }
    bboxes_640 = resp.get("bboxes_640", [])
    if not bboxes_640:
        return [], [], [], meta

    b = np.asarray(bboxes_640, dtype=np.float32)
    inv_s = 1.0 / max(float(scale), 1e-9)
    x1 = np.clip((b[:, 0] - pad_left) * inv_s, 0, orig_w).astype(int)
    y1 = np.clip((b[:, 1] - pad_top) * inv_s, 0, orig_h).astype(int)
    x2 = np.clip((b[:, 2] - pad_left) * inv_s, 0, orig_w).astype(int)
    y2 = np.clip((b[:, 3] - pad_top) * inv_s, 0, orig_h).astype(int)
    bboxes = np.stack([x1, y1, x2, y2], axis=1)
    scores = np.asarray(resp.get("scores", []), dtype=np.float32)
    class_ids = np.asarray(resp.get("class_ids", []), dtype=int)
    return bboxes, scores, class_ids, meta


class YuvNpuClient:
    """Thread-safe persistent TCP client speaking mac_npu_yuv_server (+ rgb_deneme/raw fallback)."""

    def __init__(
        self,
        host: str,
        port: int = 5555,
        timeout_s: float = 2.0,
        raw_out_fp16: bool = True,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.raw_out_fp16 = bool(raw_out_fp16)
        self._supported_ops: set[str] | None = None
        self._rejected_ops: set[str] = set()
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def _supports_op(self, op_name: str) -> bool:
        if op_name in self._rejected_ops:
            return False
        return self._supported_ops is None or op_name in self._supported_ops

    def _mark_op_unsupported(self, op_name: str) -> None:
        self._rejected_ops.add(op_name)
        if self._supported_ops is not None:
            self._supported_ops.discard(op_name)

    @property
    def supports_compact_lane_yuv(self) -> bool:
        return self._supports_op("infer_lane_yuv")

    @property
    def supports_compact_det_yuv(self) -> bool:
        return self._supports_op("infer_det_yuv")

    @property
    def supports_compact_lane_rgb(self) -> bool:
        return self._supports_op("infer_lane_rgb")

    @property
    def supports_compact_det_rgb(self) -> bool:
        return self._supports_op("infer_det_rgb")

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            try:
                sock.setsockopt(socket.SOL_SOCKET, opt, 1024 * 1024)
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
        with self._lock:
            self._close_locked()

    def _exchange_once(
        self, header: dict[str, Any], payload: bytes = b""
    ) -> tuple[dict[str, Any], bytes, int, int]:
        sock = self._sock if self._sock is not None else self._connect()
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        prefix = _LEN_STRUCT.pack(len(hdr_bytes))
        req_bytes = len(prefix) + len(hdr_bytes) + len(payload)
        if payload:
            _send_all_buffers(sock, [prefix, hdr_bytes, payload])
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
        resp_bytes = len(raw_len) + resp_hdr_len + len(resp_payload)
        return resp_hdr, resp_payload, req_bytes, resp_bytes

    def _request(
        self, header: dict[str, Any], payload: bytes = b""
    ) -> tuple[dict[str, Any], bytes, int, int]:
        with self._lock:
            had_conn = self._sock is not None
            try:
                return self._exchange_once(header, payload)
            except (OSError, EOFError, BrokenPipeError):
                self._close_locked()
                if not had_conn:
                    raise
                return self._exchange_once(header, payload)

    def _try_compact_op(
        self, op_name: str, req: dict[str, Any], wire_bytes: bytes
    ) -> tuple[dict[str, Any], bytes, int, int] | None:
        resp, payload, req_bytes, resp_bytes = self._request(req, wire_bytes)
        if resp.get("ok"):
            return resp, payload, req_bytes, resp_bytes
        err_txt = str(resp.get("error", ""))
        if "unsupported op" not in err_txt:
            raise RuntimeError(err_txt or f"{op_name} failed")
        self._mark_op_unsupported(op_name)
        return None

    def ping(self) -> dict[str, Any]:
        resp, _, _, _ = self._request({"op": "ping", "nbytes": 0})
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "ping failed"))
        self._supported_ops = {str(op) for op in resp.get("ops", [])}
        self._rejected_ops.clear()
        return resp

    def infer_yuv_i420(
        self,
        yuv_bytes: bytes,
        h: int = 640,
        w: int = 640,
        model: str = "lane",
        out_fp16: bool = False,
    ) -> tuple[list[np.ndarray], float, str, int, int]:
        raw_bytes = bytes(yuv_bytes)
        req = {
            "op": "infer_yuv_i420",
            "model": model,
            "yuv_format": "i420",
            "shape": [int(h), int(w)],
            "nbytes": len(raw_bytes),
            "out_fp16": out_fp16,
        }
        resp, payload, req_bytes, resp_bytes = self._request(req, raw_bytes)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "infer_yuv_i420 failed"))

        outputs = _decode_raw_tensor_payload(resp, payload)
        return outputs, float(resp.get("infer_ms", 0.0)), str(resp.get("provider", "")), req_bytes, resp_bytes

    def infer_rgb_u8(
        self, rgb_u8: np.ndarray, model: str = "lane", out_fp16: bool = False
    ) -> tuple[list[np.ndarray], float, str, int, int]:
        arr = np.asarray(rgb_u8, dtype=np.uint8)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        raw_bytes = arr.tobytes()
        req = {
            "op": "infer_rgb_u8",
            "model": model,
            "shape": [int(arr.shape[0]), int(arr.shape[1]), 3],
            "nbytes": len(raw_bytes),
            "out_fp16": out_fp16,
        }
        resp, payload, req_bytes, resp_bytes = self._request(req, raw_bytes)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "infer_rgb_u8 failed"))

        outputs = _decode_raw_tensor_payload(resp, payload)
        return outputs, float(resp.get("infer_ms", 0.0)), str(resp.get("provider", "")), req_bytes, resp_bytes

    def _infer_lane_rgb_bytes(
        self,
        raw_rgb_bytes: bytes,
        orig_w: int,
        orig_h: int,
        conf_thresh: float,
        iou_thresh: float,
        model: str,
        max_masks: int,
        legacy_cv2_nms: bool,
        mode: str = "rgb_fallback",
        raw_proto_masks: bool = False,
    ) -> tuple[Any, Any, list[np.ndarray], Any, dict[str, Any]] | None:
        req = {
            "op": "infer_lane_rgb",
            "model": model,
            "shape": [640, 640, 3],
            "nbytes": len(raw_rgb_bytes),
            "conf_thresh": float(conf_thresh),
            "iou_thresh": float(iou_thresh),
            "max_masks": int(max_masks),
        }
        res = self._try_compact_op("infer_lane_rgb", req, raw_rgb_bytes)
        if res is None:
            return None
        resp, payload, req_bytes, resp_bytes = res
        return _decode_compact_lane_response(
            resp,
            payload,
            orig_w=orig_w,
            orig_h=orig_h,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            legacy_cv2_nms=legacy_cv2_nms,
            mode=mode,
            req_bytes=req_bytes,
            resp_bytes=resp_bytes,
            raw_proto_masks=raw_proto_masks,
        )

    def infer_lane_frame(
        self,
        bgr_frame: np.ndarray,
        conf_thresh: float = 0.40,
        iou_thresh: float = 0.45,
        model: str = "lane",
        max_masks: int = 16,
        legacy_cv2_nms: bool = True,
        input_encoding: str = "bgr8",
        yuv_bytes: bytes | None = None,
        raw_proto_masks: bool = False,
    ) -> tuple[Any, Any, list[np.ndarray], Any, dict[str, Any]]:
        orig_h, orig_w = bgr_frame.shape[:2]

        if self.supports_compact_lane_yuv:
            wire_yuv = (
                yuv_bytes
                if yuv_bytes is not None
                else _prepare_yuv_i420_640(bgr_frame, input_encoding=input_encoding)
            )
            req = {
                "op": "infer_lane_yuv",
                "model": model,
                "yuv_format": "i420",
                "shape": [640, 640],
                "nbytes": len(wire_yuv),
                "conf_thresh": float(conf_thresh),
                "iou_thresh": float(iou_thresh),
                "max_masks": int(max_masks),
            }
            res = self._try_compact_op("infer_lane_yuv", req, wire_yuv)
            if res is not None:
                resp, payload, req_bytes, resp_bytes = res
                return _decode_compact_lane_response(
                    resp,
                    payload,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    conf_thresh=conf_thresh,
                    iou_thresh=iou_thresh,
                    legacy_cv2_nms=legacy_cv2_nms,
                    mode="yuv_compact",
                    req_bytes=req_bytes,
                    resp_bytes=resp_bytes,
                    raw_proto_masks=raw_proto_masks,
                )

        rgb_640, raw_rgb_bytes = _prepare_rgb_640(bgr_frame, input_encoding=input_encoding)

        if self.supports_compact_lane_rgb:
            rgb_out = self._infer_lane_rgb_bytes(
                raw_rgb_bytes,
                orig_w=orig_w,
                orig_h=orig_h,
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                model=model,
                max_masks=max_masks,
                legacy_cv2_nms=legacy_cv2_nms,
                mode="rgb_fallback",
                raw_proto_masks=raw_proto_masks,
            )
            if rgb_out is not None:
                return rgb_out

        outputs, srv_ms, prov, req_bytes, resp_bytes = self.infer_rgb_u8(
            rgb_640, model=model, out_fp16=self.raw_out_fp16
        )
        t_post = time.perf_counter()
        bboxes, scores, masks, class_ids = _decode_raw_lane(
            outputs,
            orig_w=orig_w,
            orig_h=orig_h,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            max_masks=max_masks,
            legacy_cv2_nms=legacy_cv2_nms,
        )
        post_ms = (time.perf_counter() - t_post) * 1000.0
        meta = {
            "provider": prov,
            "infer_ms": float(srv_ms),
            "decode_ms": 0.0,
            "post_ms": round(post_ms, 3),
            "req_bytes": req_bytes,
            "resp_bytes": resp_bytes,
            "mode": "raw_fallback",
            "masks_encoding": "full_bool",
        }
        return bboxes, scores, masks, class_ids, meta

    def infer_det_letterboxed(
        self,
        letterboxed_bgr_640: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_left: float,
        pad_top: float,
        conf_thresh: float = 0.40,
        iou_thresh: float = 0.45,
        model: str = "det",
        input_encoding: str = "bgr8",
    ) -> tuple[Any, Any, Any, dict[str, Any]]:
        if self.supports_compact_det_yuv:
            yuv_bytes = _prepare_yuv_i420_640(
                letterboxed_bgr_640, input_encoding=input_encoding
            )
            req = {
                "op": "infer_det_yuv",
                "model": model,
                "yuv_format": "i420",
                "shape": [640, 640],
                "nbytes": len(yuv_bytes),
                "conf_thresh": float(conf_thresh),
                "iou_thresh": float(iou_thresh),
            }
            res = self._try_compact_op("infer_det_yuv", req, yuv_bytes)
            if res is not None:
                resp, _, req_bytes, resp_bytes = res
                return _decode_compact_det_response(
                    resp,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    scale=scale,
                    pad_left=pad_left,
                    pad_top=pad_top,
                    mode="yuv_compact",
                    req_bytes=req_bytes,
                    resp_bytes=resp_bytes,
                )

        rgb_640, raw_rgb_bytes = _prepare_rgb_640(
            letterboxed_bgr_640, input_encoding=input_encoding
        )

        if self.supports_compact_det_rgb:
            req = {
                "op": "infer_det_rgb",
                "model": model,
                "shape": [640, 640, 3],
                "nbytes": len(raw_rgb_bytes),
                "conf_thresh": float(conf_thresh),
                "iou_thresh": float(iou_thresh),
            }
            res = self._try_compact_op("infer_det_rgb", req, raw_rgb_bytes)
            if res is not None:
                resp, _, req_bytes, resp_bytes = res
                return _decode_compact_det_response(
                    resp,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    scale=scale,
                    pad_left=pad_left,
                    pad_top=pad_top,
                    mode="rgb_fallback",
                    req_bytes=req_bytes,
                    resp_bytes=resp_bytes,
                )

        outputs, srv_ms, prov, req_bytes, resp_bytes = self.infer_rgb_u8(
            rgb_640, model=model, out_fp16=self.raw_out_fp16
        )
        t_post = time.perf_counter()
        bboxes, scores, class_ids = _decode_raw_det(
            outputs[0],
            orig_w=orig_w,
            orig_h=orig_h,
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
        )
        post_ms = (time.perf_counter() - t_post) * 1000.0
        meta = {
            "provider": prov,
            "infer_ms": float(srv_ms),
            "decode_ms": 0.0,
            "post_ms": round(post_ms, 3),
            "req_bytes": req_bytes,
            "resp_bytes": resp_bytes,
            "mode": "raw_fallback",
        }
        return bboxes, scores, class_ids, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Pure YUV420p (I420) vs RGB vs Raw Tensor NPU offload")
    parser.add_argument("--host", default="192.168.83.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args(argv)

    client = YuvNpuClient(args.host, args.port)
    try:
        info = client.ping()
        print(f"Ping OK ({args.host}:{args.port}): ops={info.get('ops')} models={list(info.get('models', {}))}")
        if not args.bench:
            return 0

        bgr = np.full((720, 1280, 3), 75, dtype=np.uint8)
        bgr[:360, :] = (160, 130, 100)
        cv2.line(bgr, (450, 720), (590, 400), (235, 235, 235), 14)
        cv2.line(bgr, (850, 720), (700, 400), (235, 235, 235), 14)
        bgr_640 = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
        rgb_640 = cv2.cvtColor(bgr_640, cv2.COLOR_BGR2RGB)
        rgb_bytes = np.ascontiguousarray(rgb_640, dtype=np.uint8).tobytes()

        # 1) Raw RGB -> Raw FP32 Tensors
        client.infer_rgb_u8(rgb_640, model="lane", out_fp16=False)
        raw_rtts, raw_srvs = [], []
        for _ in range(10):
            t0 = time.perf_counter()
            _, srv_ms, prov, rq, rs = client.infer_rgb_u8(rgb_640, model="lane", out_fp16=False)
            raw_rtts.append((time.perf_counter() - t0) * 1000.0)
            raw_srvs.append(srv_ms)
        raw_kb = (rq + rs) / 1024.0
        raw_med = float(np.median(raw_rtts))
        print(
            f"lane TENSORS: provider={prov} | wire={raw_kb:7.1f} KB | "
            f"srv={np.median(raw_srvs):5.1f} ms | RTT={raw_med:6.2f} ms"
        )

        # 2) RGB -> Compact Lane (infer_lane_rgb)
        if client.supports_compact_lane_rgb:
            client._infer_lane_rgb_bytes(rgb_bytes, 1280, 720, 0.40, 0.45, "lane", 16, True, mode="rgb_compact")
            rgb_rtts, rgb_srvs = [], []
            for _ in range(10):
                t0 = time.perf_counter()
                out = client._infer_lane_rgb_bytes(
                    rgb_bytes, 1280, 720, 0.40, 0.45, "lane", 16, True, mode="rgb_compact"
                )
                rgb_rtts.append((time.perf_counter() - t0) * 1000.0)
                assert out is not None
                rmeta = out[4]
                rgb_srvs.append(rmeta["infer_ms"] + rmeta["post_ms"])
            rgb_kb = (rmeta["req_bytes"] + rmeta["resp_bytes"]) / 1024.0
            rgb_med = float(np.median(rgb_rtts))
            print(
                f"lane RGB    : mode={rmeta['mode']} | wire={rgb_kb:7.1f} KB | "
                f"srv={np.median(rgb_srvs):5.1f} ms | RTT={rgb_med:6.2f} ms | "
                f"speedup={raw_med / max(rgb_med, 1e-6):.2f}x"
            )
        else:
            print("lane RGB    : unsupported by server")

        # 3) YUV420p (I420) -> Compact Lane (infer_lane_yuv)
        client.infer_lane_frame(bgr, model="lane")
        yuv_rtts, yuv_srvs, yuv_decs = [], [], []
        for _ in range(10):
            t0 = time.perf_counter()
            _, _, _, _, ymeta = client.infer_lane_frame(bgr, model="lane")
            yuv_rtts.append((time.perf_counter() - t0) * 1000.0)
            yuv_srvs.append(ymeta["infer_ms"] + ymeta.get("decode_ms", 0.0) + ymeta["post_ms"])
            yuv_decs.append(ymeta.get("decode_ms", 0.0))
        yuv_kb = (ymeta["req_bytes"] + ymeta["resp_bytes"]) / 1024.0
        yuv_med = float(np.median(yuv_rtts))
        print(
            f"lane YUV420 : mode={ymeta['mode']} | wire={yuv_kb:7.1f} KB | "
            f"srv={np.median(yuv_srvs):5.1f} ms (dec={np.median(yuv_decs):.2f}ms) | "
            f"RTT={yuv_med:6.2f} ms | speedup={raw_med / max(yuv_med, 1e-6):.2f}x"
        )

        # 4) YUV420p (I420) -> Compact Det (infer_det_yuv)
        client.infer_det_letterboxed(bgr_640, 1280, 720, 0.5, 0.0, 140.0, model="det")
        det_rtts, det_srvs, det_decs = [], [], []
        for _ in range(10):
            t0 = time.perf_counter()
            _, _, _, dmeta = client.infer_det_letterboxed(bgr_640, 1280, 720, 0.5, 0.0, 140.0, model="det")
            det_rtts.append((time.perf_counter() - t0) * 1000.0)
            det_srvs.append(dmeta["infer_ms"] + dmeta.get("decode_ms", 0.0) + dmeta["post_ms"])
            det_decs.append(dmeta.get("decode_ms", 0.0))
        det_kb = (dmeta["req_bytes"] + dmeta["resp_bytes"]) / 1024.0
        det_med = float(np.median(det_rtts))
        print(
            f"det  YUV420 : mode={dmeta['mode']} | wire={det_kb:7.1f} KB | "
            f"srv={np.median(det_srvs):5.1f} ms (dec={np.median(det_decs):.2f}ms) | "
            f"RTT={det_med:6.2f} ms | speedup={raw_med / max(det_med, 1e-6):.2f}x"
        )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
