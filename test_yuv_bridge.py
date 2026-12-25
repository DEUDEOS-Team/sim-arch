#!/usr/bin/env python3
"""Tests for yuv_dene: pure I420 YUV420p offload, NumPy decoder parity, legacy NMS, and fallbacks."""

from __future__ import annotations

import json
import socket
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_ONNX_CANDIDATES = (
    _THIS_DIR / "ros2_ws" / "src" / "araba" / "scripts" / "onnx",
    _THIS_DIR.parent
    / "Entegrasyon"
    / "simulation_architecture-1_yuv23"
    / "simulation_architecture-main-arch"
    / "src"
    / "araba"
    / "scripts"
    / "onnx",
    _THIS_DIR.parent
    / "Entegrasyon"
    / "simulation_architecture-1"
    / "simulation_architecture-main-arch"
    / "src"
    / "araba"
    / "scripts"
    / "onnx",
)
_ONNX_DIR = next((p for p in _ONNX_CANDIDATES if p.is_dir()), _ONNX_CANDIDATES[-1])
_LEN_STRUCT = struct.Struct("!I")

sys.path.insert(0, str(_THIS_DIR))

from mac_npu_yuv_server import (  # noqa: E402
    OnnxYuvNpuServer,
    _i420_to_nchw_f32,
    _postprocess_det_compact,
    _postprocess_lane_compact,
)
from yuv_npu_client import (  # noqa: E402
    YuvNpuClient,
    _prepare_yuv_i420_640,
    short_provider_tag,
)


@pytest.fixture(scope="module")
def yuv_server():
    """Start a local OnnxYuvNpuServer bound to 127.0.0.1:0 with lane and det ONNX models."""
    lane_path = _ONNX_DIR / "model.onnx"
    det_path = _ONNX_DIR / "detection.onnx"
    assert lane_path.is_file(), f"Missing {lane_path}"
    assert det_path.is_file(), f"Missing {det_path}"

    srv = OnnxYuvNpuServer(
        models={"lane": str(lane_path), "det": str(det_path)},
        host="127.0.0.1",
        port=0,
        provider="auto",
        warmup=True,
        threads=2,
    )
    srv.start()
    try:
        yield srv, lane_path, det_path
    finally:
        srv.shutdown()


def _synthetic_road_bgr(h: int = 720, w: int = 1280) -> np.ndarray:
    bgr = np.full((h, w, 3), 75, dtype=np.uint8)
    bgr[: h // 2, :] = (160, 130, 100)
    cv2.line(bgr, (int(w * 0.35), h), (int(w * 0.46), int(h * 0.55)), (235, 235, 235), 14)
    cv2.line(bgr, (int(w * 0.66), h), (int(w * 0.54), int(h * 0.55)), (235, 235, 235), 14)
    return bgr


def _local_lane_postprocess(outputs, orig_w: int, orig_h: int, conf_thresh: float = 0.40):
    """Reference Desktop V2-2 lane postprocess."""
    pred = outputs[0][0].T
    protos = outputs[1][0]
    num_masks = protos.shape[0]
    proto_h, proto_w = protos.shape[1], protos.shape[2]
    num_classes = pred.shape[1] - 4 - num_masks
    boxes = pred[:, :4]
    class_probs = pred[:, 4 : 4 + num_classes]
    mask_coeffs = pred[:, -num_masks:]
    scores = np.max(class_probs, axis=1)
    class_ids = np.argmax(class_probs, axis=1)
    valid = scores > conf_thresh
    boxes, scores, class_ids, mask_coeffs = (
        boxes[valid],
        scores[valid],
        class_ids[valid],
        mask_coeffs[valid],
    )
    if len(boxes) == 0:
        return [], [], [], []
    x1 = (boxes[:, 0] - boxes[:, 2] / 2) * orig_w / 640
    y1 = (boxes[:, 1] - boxes[:, 3] / 2) * orig_h / 640
    x2 = (boxes[:, 0] + boxes[:, 2] / 2) * orig_w / 640
    y2 = (boxes[:, 1] + boxes[:, 3] / 2) * orig_h / 640
    bboxes = np.stack([x1, y1, x2, y2], axis=1).astype(int)
    idx = cv2.dnn.NMSBoxes(bboxes.tolist(), scores.tolist(), conf_thresh, 0.45)
    if len(idx) == 0:
        return [], [], [], []
    idx = idx.flatten()
    bboxes, scores, mask_coeffs, class_ids = (
        bboxes[idx],
        scores[idx],
        mask_coeffs[idx],
        class_ids[idx],
    )
    proto_flat = protos.reshape(num_masks, -1)
    masks = []
    for coeff in mask_coeffs:
        m = (coeff @ proto_flat).reshape(proto_h, proto_w)
        m = 1.0 / (1.0 + np.exp(-m))
        m = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        masks.append(m > 0.5)
    return bboxes, scores, masks, class_ids


def _send_raw_frame(port: int, header: dict[str, Any], payload: bytes = b"") -> dict[str, Any]:
    """Send a single framed message over TCP and parse the JSON response header."""
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
        sock.sendall(_LEN_STRUCT.pack(len(hdr_bytes)) + hdr_bytes + payload)
        raw_len = sock.recv(_LEN_STRUCT.size)
        assert len(raw_len) == _LEN_STRUCT.size
        (resp_len,) = _LEN_STRUCT.unpack(raw_len)
        buf = bytearray()
        while len(buf) < resp_len:
            chunk = sock.recv(resp_len - len(buf))
            assert chunk, "Unexpected EOF reading server error response"
            buf.extend(chunk)
        return json.loads(bytes(buf).decode("utf-8"))


def test_ping_metadata_and_ops(yuv_server):
    srv, _, _ = yuv_server
    client = YuvNpuClient("127.0.0.1", srv.port)
    try:
        resp = client.ping()
        assert resp["ok"] is True
        assert set(resp["ops"]) >= {
            "ping",
            "infer_lane_yuv",
            "infer_det_yuv",
            "infer_yuv_i420",
            "infer_lane_rgb",
            "infer_det_rgb",
            "infer_rgb_u8",
        }
        assert "lane" in resp["models"]
        assert "det" in resp["models"]
        assert client.supports_compact_lane_yuv is True
        assert client.supports_compact_det_yuv is True
        assert client.supports_compact_lane_rgb is True
        assert client.supports_compact_det_rgb is True
    finally:
        client.close()


def test_i420_numpy_decoder_matches_opencv():
    rng = np.random.default_rng(7)
    samples = [
        _synthetic_road_bgr(720, 1280),
        rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8),
    ]
    for bgr in samples:
        yuv_bytes = _prepare_yuv_i420_640(bgr)
        assert len(yuv_bytes) == 614_400

        got = _i420_to_nchw_f32(yuv_bytes, 640, 640)
        assert got.shape == (1, 3, 640, 640)
        assert got.dtype == np.float32
        assert got.flags["C_CONTIGUOUS"]
        assert float(got.min()) >= 0.0
        assert float(got.max()) <= 1.0

        yuv_2d = np.frombuffer(yuv_bytes, dtype=np.uint8).reshape((640 * 3 // 2, 640))
        rgb_cv = cv2.cvtColor(yuv_2d, cv2.COLOR_YUV2RGB_I420).astype(np.float32) / np.float32(255.0)
        ref = np.transpose(rgb_cv, (2, 0, 1))[None, ...]

        diff = np.abs(got - ref)
        mae = float(np.mean(diff))
        max_err = float(np.max(diff))
        assert mae <= 0.4 / 255.0, f"I420 MAE too high: {mae * 255.0:.4f}/255"
        assert max_err <= 1.0 / 255.0, f"I420 max error too high: {max_err * 255.0:.4f}/255"


def test_lane_yuv_compact_wire_and_shape(yuv_server):
    srv, _, _ = yuv_server
    client = YuvNpuClient("127.0.0.1", srv.port)
    try:
        client.ping()
        img = _synthetic_road_bgr(720, 1280)
        bboxes, scores, masks, class_ids, meta = client.infer_lane_frame(
            img, conf_thresh=0.40, iou_thresh=0.45, model="lane"
        )
        assert meta["mode"] == "yuv_compact"
        assert 614_400 < meta["req_bytes"] < 630_000
        assert meta["resp_bytes"] < 300_000
        assert meta["decode_ms"] >= 0.0

        rgb_640 = cv2.cvtColor(cv2.resize(img, (640, 640), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        _, _, _, raw_req, raw_resp = client.infer_rgb_u8(rgb_640, model="lane", out_fp16=False)
        assert raw_req + raw_resp > 5_500_000
        assert (meta["req_bytes"] + meta["resp_bytes"]) < (raw_req + raw_resp) / 5

        assert len(bboxes) == len(scores) == len(masks) == len(class_ids)
        for m in masks:
            assert m.shape == (720, 1280)
            assert m.dtype == bool
    finally:
        client.close()


def test_lane_yuv_vs_rgb_onnx_parity(yuv_server):
    srv, _, _ = yuv_server
    client = YuvNpuClient("127.0.0.1", srv.port)
    try:
        client.ping()
        img = _synthetic_road_bgr(720, 1280)
        yuv_bytes = _prepare_yuv_i420_640(img)
        rgb_640 = cv2.cvtColor(cv2.resize(img, (640, 640), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

        yuv_outs, _, _, yuv_req, _ = client.infer_yuv_i420(
            yuv_bytes, h=640, w=640, model="lane", out_fp16=False
        )
        rgb_outs, _, _, rgb_req, _ = client.infer_rgb_u8(
            rgb_640, model="lane", out_fp16=False
        )

        assert 614_400 < yuv_req < 630_000
        assert 1_228_800 < rgb_req < 1_300_000
        assert len(yuv_outs) == len(rgb_outs) == 2
        assert yuv_outs[0].shape == rgb_outs[0].shape == (1, 38, 8400)
        assert yuv_outs[1].shape == rgb_outs[1].shape == (1, 32, 160, 160)

        mae_pred = float(np.mean(np.abs(yuv_outs[0] - rgb_outs[0])))
        mae_proto = float(np.mean(np.abs(yuv_outs[1] - rgb_outs[1])))
        assert mae_pred < 0.25, f"pred MAE too high: {mae_pred:.6f}"
        assert mae_proto < 0.05, f"proto MAE too high: {mae_proto:.6f}"
    finally:
        client.close()


def test_lane_compact_mask_pixel_agreement():
    rng = np.random.default_rng(123)
    pred = np.zeros((1, 38, 8400), dtype=np.float32)
    for idx, (cx, cy, bw, bh, score, cls) in enumerate(
        [(200.0, 480.0, 240.0, 220.0, 0.92, 0), (480.0, 500.0, 160.0, 200.0, 0.85, 1)]
    ):
        pred[0, 0, idx] = cx
        pred[0, 1, idx] = cy
        pred[0, 2, idx] = bw
        pred[0, 3, idx] = bh
        pred[0, 4 + cls, idx] = score
        pred[0, 6:, idx] = rng.normal(0.0, 0.4, size=32).astype(np.float32)
    protos = rng.normal(0.0, 1.0, size=(1, 32, 160, 160)).astype(np.float32)
    outputs = [pred, protos]

    ref_boxes, ref_scores, ref_masks, ref_cls = _local_lane_postprocess(outputs, 1280, 720, 0.40)
    b640, sc, cls, mshape, comp = _postprocess_lane_compact(outputs, 0.40, 0.45, 16)
    assert len(b640) == len(ref_boxes) == 2
    assert list(cls) == list(ref_cls)
    np.testing.assert_allclose(sc, ref_scores, rtol=1e-5, atol=1e-5)

    u8 = np.frombuffer(zlib.decompress(comp), dtype=np.uint8).reshape(tuple(mshape))
    for i, ref_m in enumerate(ref_masks):
        got_m = cv2.resize(u8[i], (1280, 720), interpolation=cv2.INTER_LINEAR) > 127
        agree = float(np.mean(got_m == ref_m))
        assert agree >= 0.995, f"mask {i} agreement {agree:.6f} too low"


def test_det_yuv_zero_payload_and_parity(yuv_server):
    srv, _, _ = yuv_server
    client = YuvNpuClient("127.0.0.1", srv.port)
    try:
        client.ping()
        road = _synthetic_road_bgr(720, 1280)
        letterbox = cv2.resize(road, (640, 640), interpolation=cv2.INTER_LINEAR)
        bboxes, scores, class_ids, meta = client.infer_det_letterboxed(
            letterbox, 1280, 720, 0.5, 0.0, 140.0, model="det"
        )
        assert meta["mode"] == "yuv_compact"
        assert 614_400 < meta["req_bytes"] < 630_000
        assert meta["resp_bytes"] < 1024
        assert len(bboxes) == len(scores) == len(class_ids)
    finally:
        client.close()

    pred = np.zeros((1, 33, 8400), dtype=np.float32)
    pred[0, :4, 10] = [320.0, 320.0, 80.0, 120.0]
    pred[0, 4 + 2, 10] = 0.88
    b640, sc, cls = _postprocess_det_compact(pred, 0.40, 0.45)
    assert len(b640) == 1
    assert cls == [2]
    assert pytest.approx(sc[0], abs=1e-5) == 0.88
    np.testing.assert_allclose(b640[0], [280.0, 260.0, 360.0, 380.0], atol=1e-4)


def test_legacy_cv2_nms_matches_v2_lane_test_node(yuv_server, monkeypatch):
    srv, _, _ = yuv_server
    client = YuvNpuClient("127.0.0.1", srv.port)
    try:
        masks_u8 = np.zeros((2, 160, 160), dtype=np.uint8)
        masks_u8[0, 95:115, 40:120] = 255
        masks_u8[1, 100:135, 45:145] = 255
        payload = zlib.compress(masks_u8.tobytes(), level=1)
        fake_resp = {
            "ok": True,
            "provider": "CoreMLExecutionProvider",
            "infer_ms": 12.0,
            "decode_ms": 0.3,
            "post_ms": 1.0,
            "bboxes_640": [
                [197.0, 395.0, 517.0, 445.0],
                [194.0, 401.0, 582.0, 519.0],
            ],
            "scores": [0.85, 0.78],
            "class_ids": [1, 1],
            "mask_shape": [2, 160, 160],
        }
        monkeypatch.setattr(client, "_request", lambda req, data: (fake_resp, payload, len(data), len(payload)))

        img = _synthetic_road_bgr(640, 640)
        bb_v2, sc_v2, ms_v2, cid_v2, _ = client.infer_lane_frame(
            img, conf_thresh=0.40, iou_thresh=0.45, model="lane", legacy_cv2_nms=True
        )
        assert len(bb_v2) == len(sc_v2) == len(ms_v2) == len(cid_v2) == 1
        assert pytest.approx(float(sc_v2[0]), abs=1e-5) == 0.85
        assert int(ms_v2[0].sum()) > 0

        bb_raw, sc_raw, ms_raw, cid_raw, _ = client.infer_lane_frame(
            img, conf_thresh=0.40, iou_thresh=0.45, model="lane", legacy_cv2_nms=False
        )
        assert len(bb_raw) == len(sc_raw) == len(ms_raw) == len(cid_raw) == 2
    finally:
        client.close()


def test_fallback_to_rgb_and_raw_servers(yuv_server, monkeypatch):
    srv, _, _ = yuv_server
    road = _synthetic_road_bgr(720, 1280)
    letterbox = cv2.resize(road, (640, 640), interpolation=cv2.INTER_LINEAR)

    # 1) Simulate rgb_deneme server (no YUV ops) -> rgb_fallback
    monkeypatch.setattr(srv, "SUPPORTED_OPS", ["ping", "infer_lane_rgb", "infer_det_rgb", "infer_rgb_u8"])
    client_rgb = YuvNpuClient("127.0.0.1", srv.port, raw_out_fp16=True)
    try:
        info = client_rgb.ping()
        assert info["ops"] == ["ping", "infer_lane_rgb", "infer_det_rgb", "infer_rgb_u8"]
        assert client_rgb.supports_compact_lane_yuv is False
        assert client_rgb.supports_compact_det_yuv is False
        assert client_rgb.supports_compact_lane_rgb is True
        assert client_rgb.supports_compact_det_rgb is True

        bb_l, sc_l, ms_l, cid_l, meta_l = client_rgb.infer_lane_frame(
            road, conf_thresh=0.40, iou_thresh=0.45, model="lane"
        )
        assert meta_l["mode"] == "rgb_fallback"
        assert 1_228_800 < meta_l["req_bytes"] < 1_300_000
        assert len(bb_l) == len(sc_l) == len(ms_l) == len(cid_l)

        bb_d, sc_d, cid_d, meta_d = client_rgb.infer_det_letterboxed(
            letterbox, 1280, 720, 0.5, 0.0, 140.0, model="det"
        )
        assert meta_d["mode"] == "rgb_fallback"
        assert 1_228_800 < meta_d["req_bytes"] < 1_300_000
        assert len(bb_d) == len(sc_d) == len(cid_d)
    finally:
        client_rgb.close()

    # 2) Simulate legacy server (infer_rgb_u8 only) -> raw_fallback
    monkeypatch.setattr(srv, "SUPPORTED_OPS", ["ping", "infer_rgb_u8"])
    client_raw = YuvNpuClient("127.0.0.1", srv.port, raw_out_fp16=True)
    try:
        info = client_raw.ping()
        assert info["ops"] == ["ping", "infer_rgb_u8"]
        assert client_raw.supports_compact_lane_yuv is False
        assert client_raw.supports_compact_lane_rgb is False
        assert client_raw.supports_compact_det_yuv is False
        assert client_raw.supports_compact_det_rgb is False

        bb_l, sc_l, ms_l, cid_l, meta_l = client_raw.infer_lane_frame(
            road, conf_thresh=0.40, iou_thresh=0.45, model="lane"
        )
        assert meta_l["mode"] == "raw_fallback"
        assert len(bb_l) == len(sc_l) == len(ms_l) == len(cid_l)

        bb_d, sc_d, cid_d, meta_d = client_raw.infer_det_letterboxed(
            letterbox, 1280, 720, 0.5, 0.0, 140.0, model="det"
        )
        assert meta_d["mode"] == "raw_fallback"
        assert len(bb_d) == len(sc_d) == len(cid_d)
    finally:
        client_raw.close()


def test_invalid_yuv_shape_and_oversized_payload_rejected(yuv_server):
    srv, _, _ = yuv_server

    odd_nbytes = (641 * 640 * 3) // 2
    odd_resp = _send_raw_frame(
        srv.port,
        {
            "op": "infer_lane_yuv",
            "model": "lane",
            "yuv_format": "i420",
            "shape": [641, 640],
            "nbytes": odd_nbytes,
        },
        b"\x00" * odd_nbytes,
    )
    assert odd_resp["ok"] is False

    wrong_resp = _send_raw_frame(
        srv.port,
        {
            "op": "infer_lane_yuv",
            "model": "lane",
            "yuv_format": "i420",
            "shape": [640, 640],
            "nbytes": 1234,
        },
        b"\x00" * 1234,
    )
    assert wrong_resp["ok"] is False

    oversized_resp = _send_raw_frame(
        srv.port,
        {
            "op": "infer_lane_yuv",
            "model": "lane",
            "yuv_format": "i420",
            "shape": [640, 640],
            "nbytes": 33_554_432,
        },
    )
    assert oversized_resp["ok"] is False

    client = YuvNpuClient("127.0.0.1", srv.port)
    try:
        assert client.ping()["ok"] is True
    finally:
        client.close()


def test_auto_reconnect_after_socket_drop(yuv_server):
    srv, _, _ = yuv_server
    client = YuvNpuClient("127.0.0.1", srv.port)
    try:
        road = _synthetic_road_bgr(480, 640)
        b1, s1, m1, c1, meta1 = client.infer_lane_frame(road, model="lane")
        assert meta1["mode"] == "yuv_compact"
        assert client._sock is not None
        client._sock.close()
        b2, s2, m2, c2, meta2 = client.infer_lane_frame(road, model="lane")
        assert meta2["mode"] == "yuv_compact"
        assert list(c1) == list(c2)
        assert len(m1) == len(m2)
    finally:
        client.close()


def test_short_provider_tag():
    assert short_provider_tag("CoreMLExecutionProvider") == "NPU-YUV:CoreML"
    assert short_provider_tag("CPUExecutionProvider") == "HOST-YUV:CPU"
