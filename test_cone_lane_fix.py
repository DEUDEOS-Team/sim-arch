#!/usr/bin/env python3
"""Focused regression tests for the post-first-turn cone lane-tracking fix."""

from __future__ import annotations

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
from mac_npu_yuv_server import _postprocess_lane_compact  # noqa: E402


def _make_synthetic_cone_road_bgr(
    h: int = 720,
    w: int = 1280,
    *,
    with_cone: bool = True,
    draw_left_dashed: bool = True,
    draw_right_solid: bool = True,
    lateral_shift_px: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Synthesize a perspective Gazebo-like 2-lane road with dark right shoulder & optional orange cone.

    Returns (bgr_image, expected_center_x_at_y540).
    """
    bgr = np.full((h, w, 3), (72, 72, 72), dtype=np.uint8)  # neutral asphalt
    bgr[: int(h * 0.50), :] = (230, 150, 70)  # sky

    y_vp = 0.525 * h
    slope_r = 1.54 * (w / 1280.0) / (h / 720.0)
    slope_l = -1.44 * (w / 1280.0) / (h / 720.0)
    cx = 0.5 * w + lateral_shift_px

    # Right dark shoulder outside solid right line
    for y in range(int(h * 0.52), h):
        dy = max(0.0, y - y_vp)
        xr = int(round(cx + slope_r * dy))
        if xr + 8 < w:
            bgr[y, max(0, xr + 8) :] = (8, 8, 8)

    # Solid right white edge line
    if draw_right_solid:
        p0 = (int(round(cx + slope_r * max(0.0, int(h * 0.55) - y_vp))), int(h * 0.55))
        p1 = (int(round(cx + slope_r * max(0.0, h - 1 - y_vp))), h - 1)
        cv2.line(bgr, p0, p1, (235, 235, 235), max(4, int(round(12 * w / 1280.0))))

    # Dashed left centerline (asphalt on both sides)
    if draw_left_dashed:
        for y0 in range(int(h * 0.56), h - 10, 34):
            y1 = min(h - 1, y0 + 18)
            x0 = int(round(cx + slope_l * max(0.0, y0 - y_vp)))
            x1 = int(round(cx + slope_l * max(0.0, y1 - y_vp)))
            cv2.line(bgr, (x0, y0), (x1, y1), (235, 235, 235), max(4, int(round(12 * w / 1280.0))))

    # Bright orange traffic cone with white reflective stripe & dark base on right side of lane
    if with_cone:
        cone_x = int(round(cx + slope_r * (int(h * 0.72) - y_vp) * 0.55))
        cone_y0 = int(h * 0.53)
        cone_y1 = int(h * 0.75)
        cone_hw = max(12, int(round(26 * w / 1280.0)))
        pts_cone = np.array(
            [
                [cone_x - cone_hw // 4, cone_y0],
                [cone_x + cone_hw // 4, cone_y0],
                [cone_x + cone_hw, cone_y1],
                [cone_x - cone_hw, cone_y1],
            ],
            dtype=np.int32,
        )
        # Bright orange in BGR: (B=20, G=95, R=245) -> HSV H~11, S~235, V~245
        cv2.fillPoly(bgr, [pts_cone], (20, 95, 245))
        # White reflective band across middle of cone
        sy0 = cone_y0 + (cone_y1 - cone_y0) // 3
        sy1 = cone_y0 + 2 * (cone_y1 - cone_y0) // 3
        cv2.rectangle(bgr, (cone_x - cone_hw, sy0), (cone_x + cone_hw, sy1), (245, 245, 245), -1)
        # Re-clip white band to cone silhouette by masking outside
        cone_sil = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(cone_sil, [pts_cone], 255)
        # Black base
        cv2.rectangle(
            bgr,
            (cone_x - cone_hw - 6, cone_y1 - 4),
            (cone_x + cone_hw + 6, cone_y1 + 10),
            (25, 25, 25),
            -1,
        )

    y_ref = int(round(0.75 * h))
    xl_ref = cx + slope_l * (y_ref - y_vp)
    xr_ref = cx + slope_r * (y_ref - y_vp)
    return bgr, 0.5 * (xl_ref + xr_ref)


# ─── 1. Per-class xyxy NMS tests (Root Cause A) ──────────────────────────────

def test_per_class_nms_preserves_ego_cls0_when_overlapping_cls1():
    """Overlapping cls:1 (score 0.91) must NOT suppress cls:0 (score 0.72), while duplicate cls:0 IS suppressed."""
    # cls:1 and cls:0 have xyxy IoU ~ 0.56 (> 0.45); cls:0 dup has IoU ~ 0.85 with cls:0
    bboxes = np.array(
        [
            [200, 420, 900, 700],  # cls:1 high score
            [320, 430, 980, 710],  # cls:0 ego lane (overlaps cls:1 with IoU > 0.45)
            [330, 435, 975, 708],  # cls:0 duplicate (should be suppressed)
        ],
        dtype=int,
    )
    scores = np.array([0.91, 0.72, 0.61], dtype=np.float32)
    class_ids = np.array([1, 0, 0], dtype=int)
    masks = [
        np.ones((160, 160), dtype=np.uint8) * 10,
        np.ones((160, 160), dtype=np.uint8) * 20,
        np.ones((160, 160), dtype=np.uint8) * 30,
    ]

    out_b, out_s, out_m, out_c = lt._per_class_nms_xyxy(bboxes, scores, masks, class_ids, iou_thresh=0.45)
    assert list(out_c) == [1, 0]
    assert len(out_b) == len(out_s) == len(out_m) == 2
    assert int(out_m[0][0, 0]) == 10
    assert int(out_m[1][0, 0]) == 20


def test_local_postprocess_and_server_compact_use_per_class_xyxy_nms():
    """Both local CPU postprocess() and mac_npu_yuv_server._postprocess_lane_compact() keep overlapping cls:0 + cls:1."""
    rng = np.random.default_rng(42)
    pred = np.zeros((1, 38, 8400), dtype=np.float32)

    # Detection 0: cls:1 at [120..460, 380..620] -> cx=290, cy=500, w=340, h=240
    pred[0, :4, 0] = [290.0, 500.0, 340.0, 240.0]
    pred[0, 4 + 1, 0] = 0.91
    pred[0, 6:, 0] = rng.normal(0.0, 0.3, size=32).astype(np.float32)

    # Detection 1: cls:0 at [170..500, 390..625] -> cx=335, cy=507.5, w=330, h=235 (IoU > 0.55 with cls:1!)
    pred[0, :4, 1] = [335.0, 507.5, 330.0, 235.0]
    pred[0, 4 + 0, 1] = 0.74
    pred[0, 6:, 1] = rng.normal(0.0, 0.3, size=32).astype(np.float32)

    # Detection 2: duplicate cls:0 right on top of Detection 1 -> MUST be suppressed
    pred[0, :4, 2] = [337.0, 508.0, 328.0, 234.0]
    pred[0, 4 + 0, 2] = 0.60
    pred[0, 6:, 2] = rng.normal(0.0, 0.3, size=32).astype(np.float32)

    protos = rng.normal(0.0, 0.5, size=(1, 32, 160, 160)).astype(np.float32)
    outputs = [pred, protos]

    # Local CPU postprocess
    bb_l, sc_l, ms_l, cid_l = lt.postprocess(outputs, 1280, 720)
    assert list(cid_l) == [1, 0], f"Expected [1, 0] from local postprocess, got {list(cid_l)}"
    assert len(bb_l) == len(sc_l) == len(ms_l) == 2

    # Mac server compact postprocess
    b640, sc_s, cid_s, mshape, _ = _postprocess_lane_compact(outputs, conf_thresh=0.40, iou_thresh=0.45, max_masks=16)
    assert list(cid_s) == [1, 0], f"Expected [1, 0] from server compact postprocess, got {list(cid_s)}"
    assert len(b640) == len(sc_s) == mshape[0] == 2


# ─── 2. Cone-gated white-marking fallback tests (Root Cause B) ───────────────

def test_cone_fallback_recovers_lane_with_rgb8_bgr8_bit_exact_parity():
    bgr, expected_cx = _make_synthetic_cone_road_bgr(with_cone=True, lateral_shift_px=40.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    t0 = time.perf_counter()
    mask_bgr, bbox_bgr = lt.fallback_lane_mask_from_markings(bgr, frame_enc="bgr8")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mask_rgb, bbox_rgb = lt.fallback_lane_mask_from_markings(rgb, frame_enc="rgb8")

    assert mask_bgr is not None and mask_rgb is not None
    assert bbox_bgr == bbox_rgb
    assert np.array_equal(mask_bgr, mask_rgb), "rgb8 and bgr8 fallback masks must be bit-exact"
    assert elapsed_ms < 25.0, f"fallback took too long: {elapsed_ms:.2f}ms"

    pts, _, lane_mask = lt.extract_center_points(bgr, [mask_bgr], np.array([0]), {})
    assert pts and len(pts[0]) >= lt.MIN_POINTS_FIT
    assert lane_mask is not None and int(lane_mask.sum()) > 10_000

    mid_pt = pts[0][len(pts[0]) // 2]
    assert abs(mid_pt[0] - expected_cx) < 35.0, f"Fallback center {mid_pt[0]} too far from expected {expected_cx:.1f}"


def test_cone_fallback_stays_dormant_without_cones():
    """Normal road without orange cones MUST return (None, None) so intersections/normal driving are unaffected."""
    bgr_no_cone, _ = _make_synthetic_cone_road_bgr(with_cone=False)
    rgb_no_cone = cv2.cvtColor(bgr_no_cone, cv2.COLOR_BGR2RGB)
    assert lt.fallback_lane_mask_from_markings(bgr_no_cone, frame_enc="bgr8") == (None, None)
    assert lt.fallback_lane_mask_from_markings(rgb_no_cone, frame_enc="rgb8") == (None, None)


def test_cone_fallback_handles_single_visible_line_occlusion():
    """Even when one lane line is completely occluded, the remaining line + perspective width recovers the lane."""
    for draw_l, draw_r in ((False, True), (True, False)):
        bgr, expected_cx = _make_synthetic_cone_road_bgr(
            with_cone=True, draw_left_dashed=draw_l, draw_right_solid=draw_r
        )
        mask, bbox = lt.fallback_lane_mask_from_markings(bgr, frame_enc="bgr8")
        assert mask is not None and bbox is not None, f"Failed single-line fallback (L={draw_l}, R={draw_r})"
        pts, _, _ = lt.extract_center_points(bgr, [mask], np.array([0]), {})
        assert pts and len(pts[0]) >= lt.MIN_POINTS_FIT
        mid_pt = pts[0][len(pts[0]) // 2]
        assert abs(mid_pt[0] - expected_cx) < 55.0


# ─── 3. End-to-end LaneTestYuvNode integration tests ─────────────────────────

def _make_stub_lane_node(remote):
    from cv_bridge import CvBridge

    node = lt.LaneTestYuvNode.__new__(lt.LaneTestYuvNode)
    node.bridge = CvBridge()
    node.show_window = False
    node.proc_width = 0
    node._min_infer_interval_s = 0.0
    node._last_infer_mono = -float("inf")
    node._remote = remote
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
    node._async_enabled = False

    class _FakePub:
        def __init__(self, subs=0):
            self.msgs = []
            self._subs = subs

        def publish(self, m):
            self.msgs.append(m)

        def get_subscription_count(self):
            return self._subs

    node.pub_pts = _FakePub()
    node.pub_lane_mask = _FakePub()
    node.pub_debug_img = _FakePub(subs=1)
    node.get_logger = lambda: types.SimpleNamespace(
        info=lambda *a, **k: None,
        warn=lambda *a, **k: None,
        error=lambda s, *a, **k: (_ for _ in ()).throw(AssertionError(f"Unexpected error: {s}")),
    )
    return node


def test_lane_node_uses_per_class_nms_and_cone_fallback_end_to_end(monkeypatch):
    from sensor_msgs.msg import Image

    bgr_cone, _ = _make_synthetic_cone_road_bgr(with_cone=True)
    rgb_cone = cv2.cvtColor(bgr_cone, cv2.COLOR_BGR2RGB)
    bgr_plain, _ = _make_synthetic_cone_road_bgr(with_cone=False)
    rgb_plain = cv2.cvtColor(bgr_plain, cv2.COLOR_BGR2RGB)

    # Case 1: Remote returns overlapping cls:1 (0.91) + cls:0 (0.75) proto_u8 masks -> per-class NMS keeps cls:0,
    # fallback MUST NOT even be called!
    proto_cls1 = np.zeros((160, 160), dtype=np.uint8)
    proto_cls1[95:145, 20:90] = 255
    proto_cls0 = np.zeros((160, 160), dtype=np.uint8)
    proto_cls0[95:145, 55:130] = 255

    calls = []
    mode_box = {"mode": "overlap"}

    class _Remote:
        def infer_lane_frame(self, frame, **kwargs):
            calls.append(kwargs)
            meta = {
                "provider": "CoreMLExecutionProvider",
                "mode": "yuv_compact",
                "masks_encoding": "proto_u8",
                "req_bytes": 614_500,
                "resp_bytes": 4_000,
            }
            if mode_box["mode"] == "overlap":
                return (
                    np.array([[160, 420, 760, 680], [260, 425, 920, 690]], dtype=int),
                    np.array([0.91, 0.75], dtype=np.float32),
                    [proto_cls1, proto_cls0],
                    np.array([1, 0], dtype=int),
                    meta,
                )
            # YOLO cls:0 blackout (only cls:1 proto_u8 returned)
            return (
                np.array([[160, 420, 760, 680]], dtype=int),
                np.array([0.88], dtype=np.float32),
                [proto_cls1],
                np.array([1], dtype=int),
                meta,
            )

    node = _make_stub_lane_node(_Remote())
    fb_calls = [0]
    orig_fb = lt.fallback_lane_mask_from_markings

    def _spy_fb(*a, **kw):
        fb_calls[0] += 1
        return orig_fb(*a, **kw)

    monkeypatch.setattr(lt, "fallback_lane_mask_from_markings", _spy_fb)

    def _mk_msg(rgb_arr):
        m = Image()
        m.height, m.width = rgb_arr.shape[:2]
        m.encoding = "rgb8"
        m.step = rgb_arr.shape[1] * 3
        m.data = rgb_arr.tobytes()
        return m

    # Frame 1: YOLO cls:0 healthy (saved by per-class NMS) -> 0 fallback calls
    node.image_callback(_mk_msg(rgb_cone))
    assert calls[0]["legacy_cv2_nms"] is False
    assert calls[0]["iou_thresh"] == pytest.approx(0.85)
    assert fb_calls[0] == 0
    assert len(node.pub_pts.msgs[-1].data) >= lt.MIN_POINTS_FIT * 2
    assert len(node.pub_lane_mask.msgs) == 1
    assert len(node.pub_debug_img.msgs) == 1

    # Frame 2: YOLO cls:0 drops out on cone frame (with proto_u8 cls:1 still present) -> fallback recovers!
    mode_box["mode"] = "dropout"
    node.image_callback(_mk_msg(rgb_cone))
    assert fb_calls[0] == 1
    assert len(node.pub_pts.msgs[-1].data) >= lt.MIN_POINTS_FIT * 2
    assert len(node.pub_lane_mask.msgs) == 2
    assert len(node.pub_debug_img.msgs) == 2

    # Also test draw_scale < 1.0 on fallback frame with mixed proto_u8 cls:1 + full-res fallback cls:0
    node._draw_scale = 0.5
    node.image_callback(_mk_msg(rgb_cone))
    assert len(node.pub_debug_img.msgs) == 3

    # Frame 3: YOLO cls:0 drops out on NON-cone frame -> fallback returns None -> publishes empty pts cleanly
    node._draw_scale = 1.0
    node.image_callback(_mk_msg(rgb_plain))
    assert len(node.pub_pts.msgs[-1].data) == 0
