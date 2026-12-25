#!/usr/bin/env python3
"""Equivalence, parity, and performance tests for lane_test_yuv_node & yuv_npu_client."""

from __future__ import annotations

import errno
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import lane_test_yuv_node as lt  # noqa: E402
from yuv_npu_client import (  # noqa: E402
    YuvNpuClient,
    _prepare_rgb_640,
    _prepare_yuv_i420_640,
    _send_all_buffers,
    resize_proto_mask_band,
)


# ─── Reference original implementations (pre-optimization) ───────────────────

def _ref_keep_bottom_component(m, band_ratio=lt.BOTTOM_BAND_RATIO):
    ys = np.where(m > 0)[0]
    if len(ys) == 0:
        return m
    num, labels = cv2.connectedComponents(m, connectivity=8)
    if num <= 2:
        return m
    h = m.shape[0]
    y_bottom = int(ys.max())
    band_top = max(0, int(y_bottom - h * band_ratio))
    band_labels = labels[band_top:y_bottom + 1, :]
    band_labels = band_labels[band_labels > 0]
    if len(band_labels) == 0:
        return m
    keep = np.bincount(band_labels).argmax()
    return (labels == keep).astype(np.uint8)


def _ref_extract_center_points(frame, masks, class_ids, prev_state=None):
    h, w = frame.shape[:2]
    roi_pts = lt.get_manual_roi_pts(h, w)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, roi_pts, 255)
    kernel = np.ones((7, 7), np.uint8)

    prev_cx = prev_state if isinstance(prev_state, dict) else {}

    best_m, best_area = None, 0
    for mask, cls_id in zip(masks, class_ids):
        if cls_id != 0:
            continue
        m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.bitwise_and(m, roi_mask)
        area = int(np.count_nonzero(m))
        if area > best_area:
            best_area, best_m = area, m

    new_cx = {}
    pts = []
    if best_m is not None:
        best_m = _ref_keep_bottom_component(best_m)
        for y in range(h - 1, int(h * lt.ROI_TOP), -15):
            xs = np.where(best_m[y, :] > 0)[0]
            if len(xs) == 0:
                continue
            cx = float(np.median(xs))
            if y in prev_cx:
                cx = lt.SMOOTH_ALPHA * cx + (1.0 - lt.SMOOTH_ALPHA) * prev_cx[y]
            new_cx[y] = cx
            pts.append((int(round(cx)), y))

    all_pts = [pts] if len(pts) > 0 else []
    return all_pts, new_cx, best_m


def _ref_draw_results(image, bboxes, scores, masks, class_ids, all_smooth_pts):
    h, w = image.shape[:2]
    overlay = image.copy()

    roi_pts = lt.get_manual_roi_pts(h, w)
    roi_mask_2d = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask_2d, roi_pts, 255)

    kernel = np.ones((7, 7), np.uint8)
    for mask, cls_id, bbox, score in zip(masks, class_ids, bboxes, scores):
        color = lt.CLASS_COLORS[cls_id] if cls_id < len(lt.CLASS_COLORS) else (255, 255, 255)
        m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.bitwise_and(m, roi_mask_2d)
        if cls_id == 0:
            m = _ref_keep_bottom_component(m)

        mask_bool = m.astype(bool)
        overlay[mask_bool] = (
            overlay[mask_bool] * 0.4 + np.array(color) * 0.6
        ).astype(np.uint8)

        x1, y1, x2, y2 = bbox
        cv2.putText(
            overlay, f"cls:{cls_id} {score:.2f}", (x1, max(y1 - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
        )

    result = cv2.addWeighted(image, 0.55, overlay, 0.45, 0)
    for pts in all_smooth_pts:
        for i in range(len(pts) - 1):
            cv2.line(result, pts[i], pts[i + 1], (0, 0, 255), 3)
        for pt in pts:
            cv2.circle(result, pt, 4, (0, 255, 255), -1)
    cv2.polylines(result, roi_pts, True, (0, 255, 255), 2)
    return result


def _make_road_scene(h: int = 720, w: int = 1280):
    rng = np.random.default_rng(2026)
    img = rng.integers(30, 210, size=(h, w, 3), dtype=np.uint8)

    m0 = np.zeros((h, w), dtype=bool)
    cv2.fillPoly(
        m0.view(np.uint8),
        [np.array([[(300, h), (980, h), (760, 400), (520, 400)]])],
        1,
    )
    # Disconnected far blob inside ROI to exercise keep_bottom_component
    m0[445:470, 120:190] = True

    m1 = np.zeros((h, w), dtype=bool)
    cv2.fillPoly(
        m1.view(np.uint8),
        [np.array([[(100, h), (380, h), (540, 420), (380, 420)]])],
        1,
    )

    m2 = np.zeros((h, w), dtype=bool)
    cv2.fillPoly(
        m2.view(np.uint8),
        [np.array([[(900, h), (1180, h), (900, 420), (740, 420)]])],
        1,
    )

    masks = [m0, m1, m2]
    class_ids = np.array([0, 1, 2], dtype=int)
    bboxes = np.array(
        [[300, 400, 980, h], [100, 420, 540, h], [740, 420, 1180, h]],
        dtype=int,
    )
    scores = np.array([0.92, 0.81, 0.76], dtype=np.float32)
    return img, bboxes, scores, masks, class_ids


# ─── 1. extract_center_points & keep_bottom_component bit-exact tests ────────

def test_extract_center_points_bit_exact_multi_mask_disconnected_and_ema():
    img, _, _, masks, class_ids = _make_road_scene()

    # Add a second smaller cls-0 mask + a shifted frame for multi-frame EMA testing
    m0_small = np.zeros((720, 1280), dtype=bool)
    m0_small[480:560, 900:1020] = True
    masks_multi = [m0_small, masks[0], masks[1], masks[2]]
    cids_multi = np.array([0, 0, 1, 2], dtype=int)

    ref_state = {}
    opt_state = {}
    for shift in (0, 18, -25, 40):
        shifted = [np.roll(m, shift, axis=1) for m in masks_multi]
        ref_pts, ref_state, ref_mask = _ref_extract_center_points(img, shifted, cids_multi, ref_state)
        opt_pts, opt_state, opt_mask = lt.extract_center_points(img, shifted, cids_multi, opt_state)

        assert opt_pts == ref_pts
        assert opt_state.keys() == ref_state.keys()
        for k in ref_state:
            assert opt_state[k] == pytest.approx(ref_state[k], rel=0.0, abs=1e-12)
        assert ref_mask is not None and opt_mask is not None
        assert opt_mask.shape == ref_mask.shape == (720, 1280)
        assert opt_mask.dtype == np.uint8
        assert np.array_equal(opt_mask, ref_mask)


def test_extract_center_points_bit_exact_empty_and_out_of_roi():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Empty lists
    assert lt.extract_center_points(img, [], [], {}) == ([], {}, None)

    # Non-cls-0 only
    m = np.ones((720, 1280), dtype=bool)
    assert lt.extract_center_points(img, [m], np.array([1]), {500: 640.0}) == ([], {}, None)

    # cls-0 entirely outside ROI (top half of image only)
    m_top = np.zeros((720, 1280), dtype=bool)
    m_top[:300, :] = True
    ref_out = _ref_extract_center_points(img, [m_top], np.array([0]), {})
    opt_out = lt.extract_center_points(img, [m_top], np.array([0]), {})
    assert opt_out[:2] == ref_out[:2] == ([], {})
    assert opt_out[2] is None and ref_out[2] is None


def test_extract_center_points_bit_exact_morphology_boundary_stress():
    """Stress 7x7 CLOSE+OPEN right across ROI top/bottom borders and low-res masks."""
    rng = np.random.default_rng(99)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Dense noisy mask crossing y_min (432) and y_max (633) with holes & speckles
    m_dense = rng.random((720, 1280)) > 0.35
    # Also test a low-resolution (160x160) mask needing INTER_NEAREST resize
    m_lowres = rng.random((160, 160)) > 0.40

    for mask in (m_dense, m_lowres):
        ref_pts, ref_state, ref_mask = _ref_extract_center_points(img, [mask], np.array([0]), {})
        opt_pts, opt_state, opt_mask = lt.extract_center_points(img, [mask], np.array([0]), {})
        assert opt_pts == ref_pts
        assert opt_state == ref_state
        if ref_mask is None:
            assert opt_mask is None
        else:
            assert np.array_equal(opt_mask, ref_mask)


def test_keep_bottom_component_legacy_and_band_mode():
    full = np.zeros((720, 1280), dtype=np.uint8)
    full[450:490, 200:260] = 1   # far upper component
    full[520:630, 500:750] = 1   # main lower component
    full[590:625, 100:130] = 1   # smaller component inside bottom band

    ref = _ref_keep_bottom_component(full)
    # 1) Legacy 1-arg / 2-arg call
    got_legacy = lt.keep_bottom_component(full)
    assert np.array_equal(got_legacy, ref)

    # 2) Band mode with y_off / h_total
    r0, r1 = 419, 647
    got_band = lt.keep_bottom_component(full[r0:r1, :], y_off=r0, h_total=720)
    assert np.array_equal(got_band, ref[r0:r1, :])


# ─── 2. draw_results equivalence (<= 2 uint8 levels) & speed (< 5 ms) ────────

def test_draw_results_equivalence_single_and_multi_cls0_and_text_positions():
    img, bboxes, scores, masks, class_ids = _make_road_scene()
    pts, _, lane_mask = lt.extract_center_points(img, masks, class_ids, {})

    # Standard scene (labels above r0, inside band, and straddling)
    ref = _ref_draw_results(img, bboxes, scores, masks, class_ids, pts)
    opt_6arg = lt.draw_results(img, bboxes, scores, masks, class_ids, pts)
    opt_pre = lt.draw_results(img, bboxes, scores, masks, class_ids, pts, precomputed_cls0=lane_mask)

    assert np.array_equal(opt_6arg, opt_pre), "precomputed_cls0 must match 6-arg draw_results"
    max_diff = int(np.max(np.abs(opt_6arg.astype(np.int16) - ref.astype(np.int16))))
    assert max_diff <= 2, f"draw_results max diff {max_diff} > 2"

    # Multi cls-0 masks: precomputed_cls0 MUST NOT collapse the 2nd cls-0 mask!
    m0_second = np.zeros((720, 1280), dtype=bool)
    m0_second[500:600, 950:1120] = True
    masks_2 = [masks[0], m0_second, masks[1]]
    cids_2 = np.array([0, 0, 1], dtype=int)
    # Include overlapping out-of-band labels above r0 and below r1
    bboxes_2 = np.array([[300, 120, 980, 720], [310, 124, 1120, 620], [100, 670, 540, 715]], dtype=int)
    scores_2 = np.array([0.92, 0.77, 0.81], dtype=np.float32)

    pts2, _, lm2 = lt.extract_center_points(img, masks_2, cids_2, {})
    ref2 = _ref_draw_results(img, bboxes_2, scores_2, masks_2, cids_2, pts2)
    opt2 = lt.draw_results(img, bboxes_2, scores_2, masks_2, cids_2, pts2, precomputed_cls0=lm2)
    max_diff2 = int(np.max(np.abs(opt2.astype(np.int16) - ref2.astype(np.int16))))
    assert max_diff2 <= 2, f"multi-cls0/out-of-band text max diff {max_diff2} > 2"

    # Empty detections
    ref_empty = _ref_draw_results(img, [], [], [], [], [])
    opt_empty = lt.draw_results(img, [], [], [], [], [])
    assert np.array_equal(opt_empty, ref_empty)


def test_draw_results_speed_under_5ms_at_720p_3_masks():
    img, bboxes, scores, masks, class_ids = _make_road_scene(720, 1280)
    pts, _, lane_mask = lt.extract_center_points(img, masks, class_ids, {})

    # Warmup
    lt.draw_results(img, bboxes, scores, masks, class_ids, pts)
    lt.draw_results(img, bboxes, scores, masks, class_ids, pts, precomputed_cls0=lane_mask)

    iters = 40
    t0 = time.perf_counter()
    for _ in range(iters):
        lt.draw_results(img, bboxes, scores, masks, class_ids, pts)
    ms_6arg = (time.perf_counter() - t0) * 1000.0 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        lt.draw_results(img, bboxes, scores, masks, class_ids, pts, precomputed_cls0=lane_mask)
    ms_pre = (time.perf_counter() - t1) * 1000.0 / iters

    assert ms_6arg < 5.0, f"draw_results (6-arg) too slow: {ms_6arg:.2f} ms (limit < 5.0 ms)"
    assert ms_pre < 5.0, f"draw_results (precomputed_cls0) too slow: {ms_pre:.2f} ms (limit < 5.0 ms)"


# ─── 3. YUV client rgb8 fast-path parity & sendmsg scatter-gather tests ──────

def test_rgb8_fast_path_produces_identical_yuv420p_and_rgb_bytes():
    rng = np.random.default_rng(7)
    for shape in ((720, 1280, 3), (640, 640, 3)):
        bgr = rng.integers(0, 256, size=shape, dtype=np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        yuv_from_bgr = _prepare_yuv_i420_640(bgr, input_encoding="bgr8")
        yuv_from_rgb = _prepare_yuv_i420_640(rgb, input_encoding="rgb8")
        assert len(yuv_from_rgb) == 614_400
        assert yuv_from_rgb == yuv_from_bgr

        rgb_arr_b, rgb_bytes_b = _prepare_rgb_640(bgr, input_encoding="bgr8")
        rgb_arr_r, rgb_bytes_r = _prepare_rgb_640(rgb, input_encoding="rgb8")
        assert rgb_bytes_r == rgb_bytes_b
        assert np.array_equal(rgb_arr_r, rgb_arr_b)


def test_send_all_buffers_partial_writes_and_fallbacks():
    buffers = [b"HEAD", b"123456", b"ABCDEFGHIJ"]
    expected = b"".join(buffers)

    # 1) Partial sendmsg writes across buffer boundaries
    class _PartialSendmsgSock:
        def __init__(self, chunk_sizes):
            self._chunks = list(chunk_sizes)
            self.sent = bytearray()

        def sendmsg(self, bufs):
            flat = b"".join(bytes(b) for b in bufs)
            n = min(len(flat), self._chunks.pop(0))
            self.sent.extend(flat[:n])
            return n

        def sendall(self, data):
            raise AssertionError("sendall should not be called when sendmsg succeeds")

    s_part = _PartialSendmsgSock([3, 4, 3, 5, 10])
    _send_all_buffers(s_part, buffers)
    assert bytes(s_part.sent) == expected

    # 2) Mock socket without sendmsg -> falls back to sendall
    class _NoSendmsgSock:
        def __init__(self):
            self.sent = bytearray()

        def sendall(self, data):
            self.sent.extend(data)

    s_no = _NoSendmsgSock()
    _send_all_buffers(s_no, buffers)
    assert bytes(s_no.sent) == expected

    # 3) sendmsg raising ENOSYS -> falls back to sendall
    class _EnosysSock:
        def __init__(self):
            self.sent = bytearray()

        def sendmsg(self, bufs):
            raise OSError(errno.ENOSYS, "not implemented")

        def sendall(self, data):
            self.sent.extend(data)

    s_enosys = _EnosysSock()
    _send_all_buffers(s_enosys, buffers)
    assert bytes(s_enosys.sent) == expected

    # 4) BrokenPipeError must NOT be swallowed by sendall fallback
    class _BrokenSock:
        def sendmsg(self, bufs):
            raise BrokenPipeError("peer reset")

        def sendall(self, data):
            raise AssertionError("must not fall back on BrokenPipeError")

    with pytest.raises(BrokenPipeError):
        _send_all_buffers(_BrokenSock(), buffers)


# ─── 4. Fast zero-copy ROS Image decode test ─────────────────────────────────

def test_decode_ros_image_fast_zero_copy_and_fallback():
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    raw = rgb.tobytes()

    class _FakeBridge:
        def __init__(self):
            self.called = 0

        def imgmsg_to_cv2(self, msg, enc):
            self.called += 1
            return np.zeros((msg.height, msg.width, 3), dtype=np.uint8)

    bridge = _FakeBridge()

    # Packed rgb8: zero-copy, does NOT call CvBridge
    msg_rgb = types.SimpleNamespace(height=720, width=1280, step=1280 * 3, encoding="rgb8", data=raw)
    arr, enc = lt._decode_ros_image_fast(msg_rgb, bridge)
    assert enc == "rgb8"
    assert bridge.called == 0
    assert np.array_equal(arr, rgb)

    # Padded step > w * 3
    padded = np.zeros((10, 16 * 3 + 4), dtype=np.uint8)
    small = rng.integers(0, 256, size=(10, 16, 3), dtype=np.uint8)
    padded[:, : 16 * 3] = small.reshape(10, 16 * 3)
    msg_pad = types.SimpleNamespace(
        height=10, width=16, step=16 * 3 + 4, encoding="bgr8", data=padded.tobytes()
    )
    arr_p, enc_p = lt._decode_ros_image_fast(msg_pad, bridge)
    assert enc_p == "bgr8"
    assert bridge.called == 0
    assert np.array_equal(arr_p, small)

    # Unsupported encoding falls back to CvBridge
    msg_rgba = types.SimpleNamespace(height=10, width=16, step=16 * 4, encoding="rgba8", data=b"\x00" * (10 * 64))
    _, enc_fb = lt._decode_ros_image_fast(msg_rgba, bridge)
    assert enc_fb == "bgr8"
    assert bridge.called == 1


def test_lane_node_image_callback_rgb8_fast_path_and_wall_fps():
    """Verify rgb8 zero-copy fast path, wall_fps tracking, HUD format, and safe mask buffer reuse."""
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    img_bgr, bboxes, scores, masks, class_ids = _make_road_scene(720, 1280)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    node = lt.LaneTestYuvNode.__new__(lt.LaneTestYuvNode)
    node.bridge = CvBridge()
    node.show_window = False
    node.proc_width = 0
    node._min_infer_interval_s = 0.0
    node._last_infer_mono = -float("inf")
    node._remote_model = "lane"
    node._remote_active = True
    node._remote_tag = "NPU-YUV:CoreML"
    node._wire_prefix = "NPU-YUV"
    node._remote_retry_after = 0.0
    node._last_wire_kb = 0.0
    node._draw_scale = 1.0
    node._smooth_state = {}
    node._fps = 0.0
    node._last_cb = None
    node._wall_fps = 0.0
    node._last_cb_wall = None
    node._frame_count = 0
    node._lane_mask_buf = None
    node._clock = None
    node.on_gpu = False

    class _FakePub:
        def __init__(self, subs=0):
            self.msgs = []
            self._subs = subs

        def publish(self, m):
            self.msgs.append(m)

        def get_subscription_count(self):
            return self._subs

    class _FakeLogger:
        def __init__(self):
            self.infos = []

        def info(self, s, *a, **kw):
            self.infos.append(str(s))

        def warn(self, s, *a, **kw):
            pass

        def error(self, s, *a, **kw):
            raise AssertionError(f"Unexpected error log: {s}")

    seen_encodings = []

    class _FakeRemote:
        def infer_lane_frame(self, frame, **kwargs):
            seen_encodings.append(kwargs.get("input_encoding"))
            return (
                bboxes,
                scores,
                masks,
                class_ids,
                {
                    "provider": "CoreMLExecutionProvider",
                    "mode": "yuv_compact",
                    "req_bytes": 614_500,
                    "resp_bytes": 5_000,
                },
            )

    node._remote = _FakeRemote()
    node.pub_pts = _FakePub()
    node.pub_lane_mask = _FakePub()
    node.pub_debug_img = _FakePub(subs=1)
    logger = _FakeLogger()
    node.get_logger = lambda: logger

    msg = Image()
    msg.height, msg.width = 720, 1280
    msg.encoding = "rgb8"
    msg.step = 1280 * 3
    msg.data = img_rgb.tobytes()

    # Run 2 frames to populate both _fps and _wall_fps
    node.image_callback(msg)
    time.sleep(0.01)
    node.image_callback(msg)

    assert seen_encodings == ["rgb8", "rgb8"]
    assert node._fps > 0.0
    assert node._wall_fps > 0.0
    assert len(node.pub_pts.msgs) == 2
    assert len(node.pub_pts.msgs[0].data) > 0
    assert len(node.pub_lane_mask.msgs) == 2
    assert len(node.pub_debug_img.msgs) == 2
    # Both published lane masks must retain valid 0/255 mono8 data independently
    m0 = np.frombuffer(node.pub_lane_mask.msgs[0].data, dtype=np.uint8)
    m1 = np.frombuffer(node.pub_lane_mask.msgs[1].data, dtype=np.uint8)
    assert int(m0.max()) == 255 and int(m1.max()) == 255
    assert np.array_equal(m0, m1)


def test_resize_proto_mask_band_and_proto_u8_pipeline_bit_exact():
    """GCD-aligned ROI-band proto mask decode must be bit-exact with full-frame INTER_LINEAR > 127."""
    rng = np.random.default_rng(77)
    proto0 = rng.integers(0, 256, size=(160, 160), dtype=np.uint8)
    proto1 = rng.integers(0, 256, size=(160, 160), dtype=np.uint8)
    proto2 = rng.integers(0, 256, size=(160, 160), dtype=np.uint8)

    for orig_w, orig_h in ((1280, 720), (640, 480), (640, 640), (1920, 1080), (1000, 721)):
        full = (cv2.resize(proto0, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
        r0 = max(0, int(orig_h * lt.ROI_TOP) - 13)
        r1 = min(orig_h, int(orig_h * lt.ROI_BOT) + 14)
        got = resize_proto_mask_band(proto0, orig_w, orig_h, r0, r1)
        assert got.dtype == np.uint8
        assert np.array_equal(got, full[r0:r1])

    # End-to-end extract_center_points + draw_results parity with proto_u8 masks at 1280x720
    img = rng.integers(20, 220, size=(720, 1280, 3), dtype=np.uint8)
    protos = [proto0, proto1, proto2]
    full_bools = [
        cv2.resize(p, (1280, 720), interpolation=cv2.INTER_LINEAR) > 127
        for p in protos
    ]
    cids = np.array([0, 1, 2], dtype=int)
    bboxes = np.array([[200, 410, 900, 700], [50, 430, 420, 710], [820, 420, 1200, 710]], dtype=int)
    scores = np.array([0.91, 0.84, 0.72], dtype=np.float32)

    pts_full, st_full, lm_full = lt.extract_center_points(img, full_bools, cids, {})
    pts_proto, st_proto, lm_proto = lt.extract_center_points(
        img, protos, cids, {}, masks_are_proto_u8=True
    )
    assert pts_proto == pts_full
    assert st_proto == st_full
    assert np.array_equal(lm_proto, lm_full)

    vis_full = lt.draw_results(img, bboxes, scores, full_bools, cids, pts_full, precomputed_cls0=lm_full)
    vis_proto = lt.draw_results(
        img, bboxes, scores, protos, cids, pts_proto,
        precomputed_cls0=lm_proto, masks_are_proto_u8=True,
    )
    assert np.array_equal(vis_proto, vis_full)


def test_async_worker_decouples_npu_from_main_thread_qt5_ui(monkeypatch):
    """Worker thread runs NPU+extract+publish; imshow/waitKey run ONLY on the main thread timer."""
    import threading
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    img_bgr, bboxes, scores, masks, class_ids = _make_road_scene(720, 1280)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    main_tid = threading.get_ident()
    imshow_tids = []
    waitkey_tids = []
    worker_tids = []
    got_yuv_bytes = []

    monkeypatch.setattr(lt.cv2, "imshow", lambda _win, _img: imshow_tids.append(threading.get_ident()))
    monkeypatch.setattr(lt.cv2, "waitKey", lambda _ms: (waitkey_tids.append(threading.get_ident()), -1)[1])

    node = lt.LaneTestYuvNode.__new__(lt.LaneTestYuvNode)
    node.bridge = CvBridge()
    node.show_window = True
    node.proc_width = 0
    node._min_infer_interval_s = 0.0
    node._last_infer_mono = -float("inf")
    node._remote_model = "lane"
    node._remote_active = True
    node._remote_tag = "NPU-YUV:CoreML"
    node._wire_prefix = "NPU-YUV"
    node._remote_retry_after = 0.0
    node._last_wire_kb = 0.0
    node._draw_scale = 1.0
    node._smooth_state = {}
    node._fps = 0.0
    node._last_cb = None
    node._wall_fps = 0.0
    node._last_cb_wall = None
    node._frame_count = 0
    node._lane_mask_buf = None
    node._last_draw_ms = 0.0
    node._last_srv_ms = 0.0
    node._last_mask_count = 0
    node._clock = None
    node.on_gpu = False
    node._async_enabled = True
    node._stop_event = threading.Event()
    node._pending_cond = threading.Condition()
    node._pending_item = None
    node._post_cond = threading.Condition()
    node._post_item = None
    node._ui_lock = threading.Lock()
    node._latest_ui = None
    node._last_ui_pump_mono = time.monotonic()

    done_ev = threading.Event()
    post_tids = []

    class _FakePub:
        def __init__(self, notify_on_pub=False):
            self.msgs = []
            self._notify = notify_on_pub

        def publish(self, m):
            self.msgs.append(m)
            if self._notify:
                post_tids.append(threading.get_ident())
                done_ev.set()

        def get_subscription_count(self):
            return 0

    class _FakeRemote:
        supports_compact_lane_yuv = True

        def infer_lane_frame(self, frame, **kwargs):
            worker_tids.append(threading.get_ident())
            got_yuv_bytes.append(kwargs.get("yuv_bytes"))
            return (
                bboxes,
                scores,
                masks,
                class_ids,
                {
                    "provider": "CoreMLExecutionProvider",
                    "mode": "yuv_compact",
                    "infer_ms": 20.0,
                    "decode_ms": 1.5,
                    "post_ms": 0.5,
                    "req_bytes": 614_500,
                    "resp_bytes": 5_000,
                },
            )

        def close(self):
            pass

    node._remote = _FakeRemote()
    node.pub_pts = _FakePub(notify_on_pub=True)
    node.pub_lane_mask = _FakePub()
    node.pub_debug_img = _FakePub()
    node.get_logger = lambda: types.SimpleNamespace(
        info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: None
    )

    node._post_thread = threading.Thread(target=node._post_loop, daemon=True)
    node._npu_thread = threading.Thread(target=node._npu_loop, daemon=True)
    node._worker_thread = node._npu_thread
    node._post_thread.start()
    node._npu_thread.start()
    try:
        msg = Image()
        msg.height, msg.width = 720, 1280
        msg.encoding = "rgb8"
        msg.step = 1280 * 3
        msg.data = img_rgb.tobytes()

        node.image_callback(msg)
        assert done_ev.wait(timeout=2.0), "3-stage pipeline did not publish center_pts in time"
        assert worker_tids and worker_tids[0] != main_tid
        assert post_tids and post_tids[0] not in (main_tid, worker_tids[0])
        assert isinstance(got_yuv_bytes[0], bytes) and len(got_yuv_bytes[0]) == 614_400
        # Background threads must NEVER call imshow/waitKey
        assert imshow_tids == [] and waitkey_tids == []

        # Main thread timer renders UI safely
        node._ui_timer_callback()
        assert imshow_tids == [main_tid]
        assert waitkey_tids == [main_tid]
    finally:
        node._stop_event.set()
        with node._pending_cond:
            node._pending_cond.notify_all()
        with node._post_cond:
            node._post_cond.notify_all()
        node._npu_thread.join(timeout=2.0)
        node._post_thread.join(timeout=2.0)
        assert not node._npu_thread.is_alive()
        assert not node._post_thread.is_alive()


# ─── 5. yuv2.3 pipelined 2-worker NPU pool, det rgb8 parity, cone pre-check ──

def test_2worker_pipelined_npu_pool_ordering_and_fallback_guard():
    """Verify concurrent 2-worker execution, monotonic seq drop, and no CPU fallback on worker 1."""
    import threading
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    img_bgr, bboxes, scores, masks, class_ids = _make_road_scene(720, 1280)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    node = lt.LaneTestYuvNode.__new__(lt.LaneTestYuvNode)
    node.bridge = CvBridge()
    node.show_window = False
    node.proc_width = 0
    node._min_infer_interval_s = 0.0
    node._last_infer_mono = -float("inf")
    node._remote_model = "lane"
    node._remote_active = True
    node._remote_tag = "NPU-YUV:CoreML"
    node._wire_prefix = "NPU-YUV"
    node._remote_retry_after = 0.0
    node._last_wire_kb = 0.0
    node._draw_scale = 1.0
    node._smooth_state = {}
    node._fps = 0.0
    node._last_cb = None
    node._wall_fps = 0.0
    node._last_cb_wall = None
    node._frame_count = 0
    node._lane_mask_buf = None
    node._last_draw_ms = 0.0
    node._last_srv_ms = 0.0
    node._last_mask_count = 0
    node._clock = None
    node.on_gpu = False
    node._async_enabled = True
    node._stop_event = threading.Event()
    node._pending_cond = threading.Condition()
    node._pending_item = None
    node._in_seq = 0
    node._post_cond = threading.Condition()
    node._post_item = None
    node._last_post_seq = 0
    node._ui_lock = threading.Lock()
    node._latest_ui = None
    node._last_ui_pump_mono = time.monotonic()
    node._remote_state_lock = threading.Lock()

    local_calls = []
    node._ensure_local_session = lambda: local_calls.append("local")
    node.get_logger = lambda: types.SimpleNamespace(
        info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: None
    )

    published_stamps = []
    pub_ev = threading.Event()

    class _FakePub:
        def __init__(self, notify=False):
            self.msgs = []
            self._notify = notify

        def publish(self, m):
            self.msgs.append(m)
            if self._notify:
                published_stamps.append(m.header.stamp.sec)
                pub_ev.set()

        def get_subscription_count(self):
            return 0

    node.pub_pts = _FakePub()
    node.pub_lane_mask = _FakePub(notify=True)
    node.pub_debug_img = _FakePub()

    w0_entered = threading.Event()
    w0_release = threading.Event()
    w1_entered = threading.Event()
    w1_fail = {"flag": False}
    seen_max_masks = []

    def _meta():
        return {
            "provider": "CoreMLExecutionProvider",
            "mode": "yuv_compact",
            "infer_ms": 20.0,
            "decode_ms": 1.0,
            "post_ms": 0.2,
            "req_bytes": 614_500,
            "resp_bytes": 4_000,
        }

    class _Client0:
        supports_compact_lane_yuv = True

        def infer_lane_frame(self, frame, **kwargs):
            seen_max_masks.append(kwargs.get("max_masks"))
            w0_entered.set()
            assert w0_release.wait(timeout=2.0), "w0 wait timed out"
            return bboxes, scores, masks, class_ids, _meta()

        def close(self):
            pass

    class _Client1:
        supports_compact_lane_yuv = True

        def infer_lane_frame(self, frame, **kwargs):
            seen_max_masks.append(kwargs.get("max_masks"))
            w1_entered.set()
            if w1_fail["flag"]:
                raise RuntimeError("transient w1 error")
            return bboxes, scores, masks, class_ids, _meta()

        def close(self):
            pass

    c0, c1 = _Client0(), _Client1()
    node._remote = c0
    node._remote_clients = [c0, c1]

    t_post = threading.Thread(target=node._post_loop, daemon=True)
    t0 = threading.Thread(target=node._npu_loop, args=(0, c0), daemon=True)
    t1 = threading.Thread(target=node._npu_loop, args=(1, c1), daemon=True)
    node._post_thread = t_post
    node._npu_threads = [t0, t1]
    node._npu_thread = t0
    node._worker_thread = t0
    t_post.start()
    t0.start()
    t1.start()

    try:
        def _mk_msg(stamp_sec):
            m = Image()
            m.header.stamp.sec = stamp_sec
            m.height, m.width = 720, 1280
            m.encoding = "rgb8"
            m.step = 1280 * 3
            m.data = img_rgb.tobytes()
            return m

        # Frame 1 enters worker 0 and blocks
        node.image_callback(_mk_msg(101))
        assert w0_entered.wait(timeout=2.0)

        # Frame 2 enters worker 1 concurrently while worker 0 is blocked, finishes first
        node.image_callback(_mk_msg(102))
        assert w1_entered.wait(timeout=2.0)
        assert pub_ev.wait(timeout=2.0)
        assert published_stamps == [102]

        # Now release stale frame 1 from worker 0 -> must be dropped by monotonic seq guard
        w0_release.set()
        time.sleep(0.1)
        assert published_stamps == [102]
        assert all(mm == 8 for mm in seen_max_masks)

        # Failover guard: secondary worker must never invoke local CPU fallback
        w1_fail["flag"] = True
        assert node._run_inference(
            _mk_msg(103).header, img_rgb, "rgb8", client=c1, allow_local_fallback=False
        ) is None
        assert node._remote_active is False
        assert local_calls == []
        assert node._run_inference(
            _mk_msg(104).header, img_rgb, "rgb8", client=c1, allow_local_fallback=False
        ) is None
        assert local_calls == []
    finally:
        w0_release.set()
        node._stop_event.set()
        with node._pending_cond:
            node._pending_cond.notify_all()
        with node._post_cond:
            node._post_cond.notify_all()
        t0.join(timeout=2.0)
        t1.join(timeout=2.0)
        t_post.join(timeout=2.0)
        assert not t0.is_alive()
        assert not t1.is_alive()
        assert not t_post.is_alive()


def test_det_letterboxed_rgb8_input_encoding_parity(monkeypatch):
    """infer_det_letterboxed(input_encoding='rgb8') sends identical YUV/RGB bytes as 'bgr8'."""
    rng = np.random.default_rng(123)
    bgr = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    for supports_yuv in (True, False):
        captured = []
        client = YuvNpuClient("127.0.0.1", 5555)
        client._supported_ops = {"infer_det_yuv"} if supports_yuv else {"infer_det_rgb"}

        def _fake_req(header, payload=b""):
            captured.append((header["op"], payload))
            return (
                {"ok": True, "provider": "CoreML", "bboxes_640": [], "scores": [], "class_ids": []},
                b"",
                len(payload),
                0,
            )

        monkeypatch.setattr(client, "_request", _fake_req)
        client.infer_det_letterboxed(bgr, 1280, 720, 0.5, 0.0, 140.0, input_encoding="bgr8")
        client.infer_det_letterboxed(rgb, 1280, 720, 0.5, 0.0, 140.0, input_encoding="rgb8")

        assert len(captured) == 2
        assert captured[0][0] == captured[1][0] == ("infer_det_yuv" if supports_yuv else "infer_det_rgb")
        assert captured[0][1] == captured[1][1]


def test_detect_orange_cones_band_fast_precheck_parity():
    """2x-strided pre-check matches full-res HSV on cone, sparse-orange, and plain frames."""
    def _ref_detect_orange(frame, r0, r1, frame_enc="bgr8"):
        h, w = frame.shape[:2]
        area_scale = (w * h) / (1280.0 * 720.0)
        min_orange = max(30, int(round(150 * area_scale)))
        min_comp_area = max(5, int(round(20 * area_scale)))
        y_top = max(0, min(r0, int(h * 0.45)))
        sub = frame[y_top:r1, :]
        hsv_code = cv2.COLOR_RGB2HSV if frame_enc == "rgb8" else cv2.COLOR_BGR2HSV
        hsv = cv2.cvtColor(sub, hsv_code)
        orange = cv2.inRange(hsv, (0, 120, 100), (22, 255, 255))
        orange_px = int(cv2.countNonZero(orange))
        if orange_px < min_orange:
            return np.zeros((r1 - r0, w), dtype=np.uint8), orange_px
        num, _, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
        cone_full = np.zeros((r1 - y_top, w), dtype=np.uint8)
        for i in range(1, num):
            if int(stats[i, cv2.CC_STAT_AREA]) < min_comp_area:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            pad_x = max(4, int(bw * 0.25))
            pad_top = max(6, int(bh * 1.2))
            pad_bot = max(12, int(bh * 2.2))
            cone_full[
                max(0, y - pad_top) : min(r1 - y_top, y + bh + pad_bot),
                max(0, x - pad_x) : min(w, x + bw + pad_x),
            ] = 255
        return cone_full[r0 - y_top : r1 - y_top, :], orange_px

    h, w = 720, 1280
    _, _, _, r0, r1 = lt._get_roi_cache(h, w)

    # 1) Plain no-cone road
    plain = np.full((h, w, 3), (72, 72, 72), dtype=np.uint8)
    m_got, px_got = lt._detect_orange_cones_band(plain, r0, r1, "bgr8")
    assert px_got == 0 and int(cv2.countNonZero(m_got)) == 0

    # 2) Sparse orange noise below threshold (40 px < 150)
    sparse = plain.copy()
    sparse[450:458, 600:605] = (20, 95, 245)
    m_sp, px_sp = lt._detect_orange_cones_band(sparse, r0, r1, "bgr8")
    assert int(cv2.countNonZero(m_sp)) == 0 and px_sp < 150

    # 3) Realistic orange cone (must be bit-exact with reference for both bgr8 and rgb8)
    cone_bgr = plain.copy()
    pts = np.array([[740, 390], [758, 390], [776, 520], [722, 520]], dtype=np.int32)
    cv2.fillPoly(cone_bgr, [pts], (20, 95, 245))
    cone_rgb = cv2.cvtColor(cone_bgr, cv2.COLOR_BGR2RGB)
    for arr, enc in ((cone_bgr, "bgr8"), (cone_rgb, "rgb8")):
        ref_m, ref_px = _ref_detect_orange(arr, r0, r1, enc)
        got_m, got_px = lt._detect_orange_cones_band(arr, r0, r1, enc)
        assert got_px == ref_px
        assert np.array_equal(got_m, ref_m)


def test_ui_max_fps_timer_period_helper():
    """ui_max_fps caps Qt5 timer rate (default 12 Hz) while <= 0.0 keeps uncapped 0.016s."""
    assert lt._compute_ui_timer_period(12.0) == pytest.approx(1.0 / 12.0)
    assert lt._compute_ui_timer_period(15.0) == pytest.approx(1.0 / 15.0)
    assert lt._compute_ui_timer_period(0.0) == pytest.approx(0.016)
    assert lt._compute_ui_timer_period(-5.0) == pytest.approx(0.016)
    assert lt._compute_ui_timer_period(120.0) == pytest.approx(0.016)


