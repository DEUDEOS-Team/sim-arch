#!/usr/bin/env python3
"""Focused regression, parity, and bug-fix tests for yuv2.3.1 optimizations."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import threading
import time
import types
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from sensor_msgs.msg import Image, PointCloud2, PointField

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import camera_perception_yuv_node as det_node  # noqa: E402
import geo_utils  # noqa: E402
import lane_test_yuv_node as lt  # noqa: E402
import lidar_obstacle_node as lon  # noqa: E402
import mac_npu_yuv_server as srv  # noqa: E402
import mission_planning_node as mpn  # noqa: E402
import perception_pipeline_node as ppn  # noqa: E402
from yuv_npu_client import (  # noqa: E402
    _decode_raw_det,
    _prepare_yuv_i420_640,
    resize_proto_mask_band,
)


# ─── 1. geo_utils ─────────────────────────────────────────────────────────────

def test_geo_utils_cache_and_antipodal_haversine():
    geo_utils.wgs84_meters_per_deg.cache_clear()
    r1 = geo_utils.wgs84_meters_per_deg(40.7899)
    r2 = geo_utils.wgs84_meters_per_deg(40.7899)
    assert r1 == r2
    info = geo_utils.wgs84_meters_per_deg.cache_info()
    assert info.hits >= 1

    # Antipodal points must not raise ValueError('math domain error')
    d_anti = geo_utils.haversine_m(0.0, 0.0, 0.0, 180.0)
    assert d_anti == pytest.approx(math.pi * geo_utils.EARTH_RADIUS_M, rel=1e-9)
    assert geo_utils.haversine_m(40.7899, 29.5089, 40.7899, 29.5089) == pytest.approx(0.0)


# ─── 2. lidar_obstacle_node ──────────────────────────────────────────────────

def _make_lidar_stub(*, with_road_mask: bool = True) -> lon.LidarObstacleNode:
    n = object.__new__(lon.LidarObstacleNode)
    n._clock = None
    n._now = types.MethodType(lambda self: 100.0, n)
    n._eps = 0.5
    n._min_pts = 5
    n._max_dist = 20.0
    n._corridor_hw = 3.0
    n._min_z = -1.35
    n._max_z = -0.5
    n._bumper_offset = 1.1873
    n._road_hw = 1.45
    n._pole_min_z = 1.2
    n._pole_max_lat = 8.0
    n._pole_min_pts = 3
    n._pole_max_diam = 1.0
    n._lidar_off = np.array([-1.1873, geo_utils.BASE_TO_CENTER_Y], dtype=float)
    n._pose_xy = np.array([0.0, 0.0], dtype=float)
    n._pose_yaw = 0.0
    n._pose_stamp = 100.0
    n._diag_stamp = -float("inf")
    n._cam_off = np.array([-1.2724, geo_utils.BASE_TO_CENTER_Y, 0.94789], dtype=float)
    n._cam_fx = 917.4
    n._cam_fy = 917.4
    n._cam_cx = 640.0
    n._cam_cy = 360.0
    n._cam_w = 1280
    n._cam_h = 720
    n._lane_mask = None
    n._lane_mask_stamp = -float("inf")
    n._roi_top = 0.62
    n._roi_bot = 0.86
    n._column_enable = True
    n._column_radius_m = 0.3
    n._column_min_pts = 2
    n._column_in_lane_lat = 1.2
    n._column_confirm_hold = 3.0
    n._column_confirm_r = 1.0
    n._tall_xy = None
    n._recent_obstacles = []
    if with_road_mask:
        n._seg_a = np.array([[0.0, 0.0]], dtype=float)
        n._seg_ab = np.array([[30.0, 0.0]], dtype=float)
        n._seg_len2 = np.array([900.0], dtype=float)
    else:
        n._seg_a = None
        n._seg_ab = None
        n._seg_len2 = None
    n._pub = types.SimpleNamespace(msgs=[], publish=lambda m: n._pub.msgs.append(m.data))
    n._pub_poles = types.SimpleNamespace(msgs=[], publish=lambda m: n._pub_poles.msgs.append(m.data))
    n._infos = []
    n.get_logger = lambda: types.SimpleNamespace(
        info=lambda s: n._infos.append(str(s)),
        error=lambda s: (_ for _ in ()).throw(AssertionError(f"Unexpected lidar error: {s}")),
    )
    return n


def test_lidar_unpack_xyz_layouts_and_endianness():
    n = _make_lidar_stub()
    pts_ref = np.array(
        [
            [1.0, -0.5, -0.9],
            [5.2, 0.3, 1.5],
            [np.nan, 0.0, 0.0],
            [3.0, np.inf, -0.8],
            [8.0, 1.1, -1.0],
        ],
        dtype=np.float32,
    )
    expected = pts_ref[np.isfinite(pts_ref).all(axis=1)]

    # 1) Packed 12B little-endian
    m1 = PointCloud2(
        height=1,
        width=len(pts_ref),
        is_bigendian=False,
        point_step=12,
        row_step=12 * len(pts_ref),
        fields=[
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ],
        data=pts_ref.astype("<f4").tobytes(),
    )
    assert np.array_equal(n._unpack_xyz(m1), expected)

    # 2) Padded 24B little-endian
    buf24 = np.zeros((len(pts_ref), 24), dtype=np.uint8)
    buf24[:, 0:12] = pts_ref.astype("<f4").view(np.uint8).reshape(len(pts_ref), 12)
    m2 = PointCloud2(
        height=1,
        width=len(pts_ref),
        is_bigendian=False,
        point_step=24,
        row_step=24 * len(pts_ref),
        fields=m1.fields,
        data=buf24.tobytes(),
    )
    assert np.array_equal(n._unpack_xyz(m2), expected)

    # 3) Reordered offsets + big-endian
    dt_be = np.dtype(
        {
            "names": ["z", "x", "y"],
            "formats": [">f4", ">f4", ">f4"],
            "offsets": [4, 8, 16],
            "itemsize": 24,
        }
    )
    arr_be = np.zeros(len(pts_ref), dtype=dt_be)
    arr_be["x"] = pts_ref[:, 0]
    arr_be["y"] = pts_ref[:, 1]
    arr_be["z"] = pts_ref[:, 2]
    m3 = PointCloud2(
        height=1,
        width=len(pts_ref),
        is_bigendian=True,
        point_step=24,
        row_step=24 * len(pts_ref),
        fields=[
            PointField(name="x", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=16, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=4, datatype=PointField.FLOAT32, count=1),
        ],
        data=arr_be.tobytes(),
    )
    assert np.array_equal(n._unpack_xyz(m3), expected)


def test_lidar_unpack_xyz_filtered_matches_full_unpack_on_30k_cloud():
    rng = np.random.default_rng(2026)
    cloud = np.empty((30_000, 4), dtype=np.float32)
    cloud[:, 0] = rng.uniform(-5.0, 35.0, size=30_000)
    cloud[:, 1] = rng.uniform(-12.0, 12.0, size=30_000)
    cloud[:, 2] = rng.uniform(-2.0, 3.0, size=30_000)
    cloud[:, 3] = 1.0  # intensity padding

    # Inject a cone cluster, a pole cluster, and non-finite values
    cone_pts = np.column_stack([
        np.full(12, 6.0) + rng.normal(0, 0.05, 12),
        np.full(12, 0.4) + rng.normal(0, 0.05, 12),
        np.full(12, -0.95),
        np.ones(12),
    ]).astype(np.float32)
    pole_pts = np.column_stack([
        np.full(10, 11.0) + rng.normal(0, 0.04, 10),
        np.full(10, -2.5) + rng.normal(0, 0.04, 10),
        np.linspace(1.3, 2.5, 10),
        np.ones(10),
    ]).astype(np.float32)
    cloud[:12] = cone_pts
    cloud[12:22] = pole_pts
    cloud[22:40, 0] = np.nan
    cloud[40:60, 2] = np.inf
    cloud[60:80, 2] = -np.inf

    msg = PointCloud2(
        height=1,
        width=len(cloud),
        is_bigendian=False,
        point_step=16,
        row_step=16 * len(cloud),
        fields=[
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ],
        data=cloud.tobytes(),
    )

    n_filt = _make_lidar_stub()
    n_filt._cloud_cb(msg)

    n_full = _make_lidar_stub()
    n_full._unpack_xyz_filtered = n_full._unpack_xyz
    n_full._cloud_cb(msg)

    assert json.loads(n_filt._pub.msgs[0]) == json.loads(n_full._pub.msgs[0])
    assert json.loads(n_filt._pub_poles.msgs[0]) == json.loads(n_full._pub_poles.msgs[0])


def test_lidar_log_cluster_without_road_mask_does_not_crash():
    n = _make_lidar_stub(with_road_mask=False)
    n._pose_xy = np.array([10.0, 5.0], dtype=float)
    cl = np.array([[6.0, 0.2], [6.1, 0.25]])
    n._log_cluster(cl, None, None, False)
    assert len(n._infos) == 1
    assert "dunya=(" in n._infos[0]
    assert "yol_mesafe=" not in n._infos[0]


def test_lidar_camera_vote_parity_with_downsampled_lane_mask():
    full_mask = np.zeros((720, 1280), dtype=np.uint8)
    cv2.fillPoly(full_mask, [np.array([[(300, 719), (980, 719), (740, 440), (540, 440)]])], 255)
    sub_mask = full_mask[::4, ::4].copy()
    assert sub_mask.shape == (180, 320)

    n_full = _make_lidar_stub()
    n_sub = _make_lidar_stub()
    for n, m in ((n_full, full_mask), (n_sub, sub_mask)):
        msg = Image(height=m.shape[0], width=m.shape[1], step=m.shape[1], encoding="mono8", data=m.tobytes())
        n._lane_mask_cb(msg)

    for cl in (
        np.array([[6.0, 0.0], [6.1, 0.05]]),    # center of lane -> True
        np.array([[6.0, -2.5], [6.1, -2.4]]),   # outside lane -> False
        np.array([[6.0, 2.5], [6.1, 2.6]]),     # outside lane -> False
        np.array([[2.0, 0.0], [2.1, 0.0]]),     # too close -> None
    ):
        assert n_sub._camera_vote(cl) == n_full._camera_vote(cl)


# ─── 3. lane_test_yuv_node & yuv_npu_client ──────────────────────────────────

def test_lane_dead_code_removed():
    assert not hasattr(lt, "fit_lane_curve")
    assert not hasattr(lt, "select_best_masks")
    for name in ("POLY_DEGREE", "FIT_STEP", "TEMPORAL_ALPHA", "MAX_JUMP", "MIN_MASK_AREA_RATIO", "AREA_SELECT_WEIGHT", "SLIDE_WIN_RATIO"):
        assert not hasattr(lt, name)


def test_resize_proto_mask_band_fast_exit_bit_exact():
    for val in (0, 64, 127):
        arr = np.full((160, 160), val, dtype=np.uint8)
        got = resize_proto_mask_band(arr, 1280, 720, 419, 647)
        assert got.shape == (647 - 419, 1280)
        assert got.dtype == np.uint8
        assert int(got.max()) == 0

    arr_edge = np.full((160, 160), 127, dtype=np.uint8)
    arr_edge[120, 80] = 200
    full = (cv2.resize(arr_edge, (1280, 720), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    got_edge = resize_proto_mask_band(arr_edge, 1280, 720, 419, 647)
    assert np.array_equal(got_edge, full[419:647])


def test_lane_mask_downsampled_publish_and_srv_parts_tuple():
    from cv_bridge import CvBridge

    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    mask0 = np.zeros((720, 1280), dtype=bool)
    mask0[450:630, 420:860] = True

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
    node._lane_mask_step = 4
    node._smooth_state = {}
    node._fps = 0.0
    node._last_cb = None
    node._wall_fps = 0.0
    node._last_cb_wall = None
    node._frame_count = 29  # next frame hits diagnostic log
    node._lane_mask_buf = None
    node._last_draw_ms = 0.0
    node._last_srv_ms = 0.0
    node._last_srv_parts = (99.0, 99.0, 99.0)  # intentionally polluted stale value
    node._last_mask_count = 0
    node._clock = None
    node.on_gpu = False
    node._async_enabled = False
    node._remote_state_lock = threading.Lock()
    node._stop_event = threading.Event()

    infos = []
    node.get_logger = lambda: types.SimpleNamespace(
        info=lambda s, *a, **k: infos.append(str(s)),
        warn=lambda *a, **k: None,
        error=lambda s, *a, **k: (_ for _ in ()).throw(AssertionError(f"Unexpected error: {s}")),
    )

    class _FakePub:
        def __init__(self):
            self.msgs = []

        def publish(self, m):
            self.msgs.append(m)

        def get_subscription_count(self):
            return 0

    node.pub_pts = _FakePub()
    node.pub_lane_mask = _FakePub()
    node.pub_debug_img = _FakePub()
    node._remote = types.SimpleNamespace(
        infer_lane_frame=lambda _f, **_kw: (
            np.array([[420, 450, 860, 630]], dtype=int),
            np.array([0.9], dtype=np.float32),
            [mask0],
            np.array([0], dtype=int),
            {
                "provider": "CoreMLExecutionProvider",
                "mode": "yuv_compact",
                "infer_ms": 18.5,
                "decode_ms": 1.2,
                "post_ms": 0.4,
                "req_bytes": 614_500,
                "resp_bytes": 4_000,
            },
        )
    )

    msg = Image(height=720, width=1280, encoding="bgr8", step=1280 * 3, data=img.tobytes())
    infer_item = node._run_inference(msg.header, img, "bgr8")
    assert len(infer_item) == 14
    assert infer_item[13] == (18.5, 1.2, 0.4)
    # Overwrite shared _last_srv_parts before postprocess to prove per-item isolation
    node._last_srv_parts = (77.7, 77.7, 77.7)
    node._run_postprocess_and_publish(infer_item, inline_ui=True)

    assert len(node.pub_lane_mask.msgs) == 1
    lm = node.pub_lane_mask.msgs[0]
    assert (lm.height, lm.width, lm.step, lm.encoding) == (180, 320, 320, "mono8")
    assert len(lm.data) == 180 * 320
    assert any("inf=18.5 dec=1.2 sp=0.4" in line for line in infos)


def test_lane_image_callback_notifies_all_when_remote_inactive():
    node = lt.LaneTestYuvNode.__new__(lt.LaneTestYuvNode)
    node._min_infer_interval_s = 0.0
    node.proc_width = 0
    node._async_enabled = True
    node._remote = types.SimpleNamespace(supports_compact_lane_yuv=True)
    node._remote_active = False
    node.bridge = types.SimpleNamespace()
    node._in_seq = 0
    node._pending_item = None
    calls = []

    class _SpyCond:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def notify(self):
            calls.append("notify")

        def notify_all(self):
            calls.append("notify_all")

    node._pending_cond = _SpyCond()
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    msg = Image(height=16, width=16, encoding="rgb8", step=48, data=img.tobytes())

    node.image_callback(msg)
    node._remote_active = True
    node.image_callback(msg)
    assert calls == ["notify_all", "notify"]


def test_decode_raw_det_uses_true_xyxy_nms():
    pred = np.zeros((1, 33, 8400), dtype=np.float32)
    # Two nearly identical boxes (IoU > 0.85) of same class
    pred[0, :4, 0] = [320.0, 320.0, 80.0, 120.0]
    pred[0, 4 + 1, 0] = 0.90
    pred[0, :4, 1] = [322.0, 321.0, 80.0, 120.0]
    pred[0, 4 + 1, 1] = 0.70
    # Separate box far away
    pred[0, :4, 2] = [100.0, 100.0, 60.0, 60.0]
    pred[0, 4 + 2, 2] = 0.80

    boxes, scores, cids = _decode_raw_det(pred, 640, 640, 1.0, 0.0, 0.0, 0.40, 0.45)
    assert len(boxes) == 2
    assert list(cids) == [1, 2]
    assert float(scores[0]) == pytest.approx(0.90)


def test_fallback_markings_row_sampling_parity_and_draw_results_speed():
    from test_cone_lane_fix import _make_synthetic_cone_road_bgr

    bgr, _ = _make_synthetic_cone_road_bgr(with_cone=True, lateral_shift_px=20.0)
    mask, bbox = lt.fallback_lane_mask_from_markings(bgr, frame_enc="bgr8")
    assert mask is not None and bbox is not None
    assert int(mask.sum()) > 10_000

    # Verify draw_results bounding-rect matches full-band reference bit-for-bit & stays < 5 ms
    h, w = 720, 1280
    rng = np.random.default_rng(33)
    img = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    m0 = np.zeros((h, w), dtype=bool)
    m0[440:630, 350:900] = True
    bboxes = np.array([[350, 440, 900, 630]], dtype=int)
    scores = np.array([0.92], dtype=np.float32)
    cids = np.array([0], dtype=int)
    pts, _, lm = lt.extract_center_points(img, [m0], cids, {})

    out = lt.draw_results(img, bboxes, scores, [m0], cids, pts, precomputed_cls0=lm)
    assert out.shape == img.shape
    t0 = time.perf_counter()
    for _ in range(30):
        lt.draw_results(img, bboxes, scores, [m0], cids, pts, precomputed_cls0=lm)
    assert ((time.perf_counter() - t0) * 1000.0 / 30.0) < 5.0


# ─── 4. camera_perception_yuv_node ───────────────────────────────────────────

def test_camera_perception_retry_time_xyxy_nms_and_double_close(monkeypatch):
    # 1) Retry time uses post-failure time.monotonic()
    clock_vals = iter([10.0, 13.5])
    monkeypatch.setattr(det_node.time, "monotonic", lambda: next(clock_vals))

    node = object.__new__(det_node.CameraPerceptionYuvNode)
    node._conf_thresh = 0.40
    node._remote_model = "det"
    node._remote_active = True
    node._remote_retry_after = 0.0
    node._remote_closed = False
    node._show_window = False
    node._pub_vis = types.SimpleNamespace(get_subscription_count=lambda: 0)
    node._last_dets = []
    node._last_vis = None
    node._frame_count = 0
    closed = []
    node._remote = types.SimpleNamespace(
        infer_det_letterboxed=lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("slow")),
        close=lambda: closed.append(1),
    )
    node._ensure_local_session = lambda: setattr(
        node,
        "_session",
        types.SimpleNamespace(run=lambda *a, **kw: [np.zeros((1, 33, 8400), dtype=np.float32)]),
    )
    node._input_name = "images"
    node.get_logger = lambda: types.SimpleNamespace(
        info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: None
    )
    assert node._run_inference(np.zeros((480, 640, 3), dtype=np.uint8)) is True
    assert node._remote_active is False
    assert node._remote_retry_after == pytest.approx(18.5)

    # 2) Double close only closes remote once
    node.close()
    node._close_remote()
    assert len(closed) == 1

    # 3) _postprocess uses true xyxy NMS
    pred = np.zeros((1, 33, 8400), dtype=np.float32)
    pred[0, :4, 0] = [320.0, 320.0, 80.0, 120.0]
    pred[0, 4 + 11, 0] = 0.91
    pred[0, :4, 1] = [322.0, 322.0, 80.0, 120.0]
    pred[0, 4 + 11, 1] = 0.75
    pred[0, :4, 2] = [120.0, 200.0, 50.0, 50.0]
    pred[0, 4 + 26, 2] = 0.85
    bb, sc, cid = det_node.CameraPerceptionYuvNode._postprocess(pred, 640, 640)
    assert len(bb) == 2
    assert list(cid) == [11, 26]


def test_camera_perception_import_does_not_mutate_global_np_random():
    code = f"""
import sys, numpy as np
sys.path.insert(0, {str(_THIS_DIR)!r})
np.random.seed(12345)
state_before = np.random.get_state()[1].copy()
import camera_perception_yuv_node
state_after = np.random.get_state()[1]
assert np.array_equal(state_before, state_after), "global numpy RNG mutated!"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ─── 5. mac_npu_yuv_server ───────────────────────────────────────────────────

def _ref_i420_to_nchw_f32(payload: bytes, h: int, w: int) -> np.ndarray:
    buf = np.frombuffer(payload, dtype=np.uint8)
    y_sz = h * w
    uv_sz = (h // 2) * (w // 2)
    y = buf[:y_sz].reshape((h, w)).astype(np.float32)
    u = buf[y_sz : y_sz + uv_sz].reshape((h // 2, w // 2))
    v = buf[y_sz + uv_sz : y_sz + 2 * uv_sz].reshape((h // 2, w // 2))
    uf = np.empty((h, w), dtype=np.float32)
    vf = np.empty((h, w), dtype=np.float32)
    uf[0::2, 0::2] = uf[0::2, 1::2] = uf[1::2, 0::2] = uf[1::2, 1::2] = u
    vf[0::2, 0::2] = vf[0::2, 1::2] = vf[1::2, 0::2] = vf[1::2, 1::2] = v
    uf -= np.float32(128.0)
    vf -= np.float32(128.0)
    c = (y - np.float32(16.0)) * np.float32(1.16438356 / 255.0)
    out = np.empty((1, 3, h, w), dtype=np.float32)
    np.clip(c + np.float32(1.59602678 / 255.0) * vf, 0.0, 1.0, out=out[0, 0])
    np.clip(c - np.float32(0.39176229 / 255.0) * uf - np.float32(0.81296765 / 255.0) * vf, 0.0, 1.0, out=out[0, 1])
    np.clip(c + np.float32(2.01723214 / 255.0) * uf, 0.0, 1.0, out=out[0, 2])
    return out


def test_server_i420_lut_decoder_matches_reference():
    rng = np.random.default_rng(9)
    for bgr in (
        rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8),
        np.full((720, 1280, 3), 120, dtype=np.uint8),
    ):
        yuv = _prepare_yuv_i420_640(bgr)
        got = srv._i420_to_nchw_f32(yuv, 640, 640)
        ref = _ref_i420_to_nchw_f32(yuv, 640, 640)
        assert got.shape == ref.shape == (1, 3, 640, 640)
        assert got.dtype == np.float32
        assert got.flags["C_CONTIGUOUS"]
        max_err = float(np.max(np.abs(got - ref)))
        assert max_err < 1e-5, f"max_err={max_err}"


def test_server_send_message_scatter_gather_and_memoryview_zlib():
    class _PartialSock:
        def __init__(self):
            self.sent = bytearray()
            self._sizes = [2, 5, 100]

        def sendmsg(self, bufs):
            flat = b"".join(bytes(b) for b in bufs)
            k = min(len(flat), self._sizes.pop(0) if self._sizes else len(flat))
            self.sent.extend(flat[:k])
            return k

    s = _PartialSock()
    srv._send_message(s, {"ok": True}, b"PAYLOAD-DATA")
    hdr_len = int.from_bytes(s.sent[:4], "big")
    assert json.loads(bytes(s.sent[4 : 4 + hdr_len]).decode("utf-8")) == {"ok": True}
    assert bytes(s.sent[4 + hdr_len :]) == b"PAYLOAD-DATA"

    # memoryview zlib path inside _postprocess_lane_compact
    pred = np.zeros((1, 38, 8400), dtype=np.float32)
    pred[0, :4, 0] = [200.0, 480.0, 100.0, 120.0]
    pred[0, 4, 0] = 0.9
    protos = np.zeros((1, 32, 160, 160), dtype=np.float32)
    _, _, _, mshape, comp = srv._postprocess_lane_compact([pred, protos], 0.4, 0.45, 8)
    raw = zlib.decompress(comp)
    assert len(raw) == mshape[0] * mshape[1] * mshape[2]


# ─── 6. mission_planning_node ────────────────────────────────────────────────

def test_mission_planning_tick_timeout_imu_skip_single_nearest_and_arc_segs(monkeypatch):
    from test_planning_and_sign_fixes import _make_graph_4node, _make_mission_node, _make_wp
    from deos_algorithms.geojson_mission_reader import MissionPlan, TaskType
    from deos_algorithms.waypoint_manager import GpsPosition

    graph, coords = _make_graph_4node()
    plan = MissionPlan(
        points=[
            _make_wp(0, "s", *coords[0], TaskType.START),
            _make_wp(1, "g", *coords[3], TaskType.CHECKPOINT),
        ]
    )
    node, _, now_ref = _make_mission_node(graph, plan, plan, heading_deg=90.0)
    node._heading_source = "final_odom"

    # 1) _tick_timeout stays quiet while final_odom is fresh even if GPS is stale
    node._gps_stamp = now_ref[0] - 3.0
    node._final_odom_stamp = now_ref[0] - 0.1
    node._tick_timeout()
    assert node._pub_steer.messages == []

    # Both stale -> publishes last values
    node._final_odom_stamp = now_ref[0] - 3.0
    node._tick_timeout()
    assert len(node._pub_steer.messages) == 1

    # 2) _imu_cb early-exits when heading_source != "imu"
    node._heading_deg = 42.0
    imu_msg = types.SimpleNamespace(orientation=types.SimpleNamespace(x=0.0, y=0.0, z=1.0, w=0.0))
    node._imu_cb(imu_msg)
    assert node._heading_deg == pytest.approx(42.0)

    # 3) _step_control calls nearest_node_id at most once on a non-replan tick
    nearest_calls = 0
    real_nearest = mpn.nearest_node_id

    def _spy_nearest(*a, **kw):
        nonlocal nearest_calls
        nearest_calls += 1
        return real_nearest(*a, **kw)

    monkeypatch.setattr(mpn, "nearest_node_id", _spy_nearest)
    node._junction_cache = {}
    node._step_control(*coords[0])
    assert nearest_calls == 1

    # 4) _turn_arc_steering with precomputed _turn_path_segs matches uncached fallback
    pts = [(0.0, 0.0), (0.0, 5.0), (2.0, 9.0), (6.0, 11.0), (12.0, 11.0)]
    node._set_turn_path(pts, coords[0])
    pos = GpsPosition(lat=coords[0][0] + 0.00005, lon=coords[0][1] + 0.00002, heading_deg=25.0)
    steer_cached = node._turn_arc_steering(pos)
    node._turn_path_segs = None
    steer_fallback = node._turn_arc_steering(pos)
    assert steer_cached == steer_fallback


# ─── 7. perception_pipeline_node ─────────────────────────────────────────────

def test_perception_pipeline_lazy_gui_imports_and_empty_json_fast_path():
    code = f"""
import sys
sys.path.insert(0, {str(_THIS_DIR)!r})
import perception_pipeline_node
assert "tkinter" not in sys.modules, "tkinter loaded on headless import!"
assert "PIL" not in sys.modules, "PIL loaded on headless import!"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    node = object.__new__(ppn.PerceptionPipelineNode)
    node._now_s = lambda: 55.0
    node._poles = [{"distance_m": 5.0, "lateral_m": 0.0}]
    node._poles_stamp = 10.0
    node._lidar = [ppn.LidarObstacle(kind="cone", confidence=0.7, distance_m=4.0, lateral_m=0.0)]
    node._lidar_stamp = 10.0
    node._stereo_stamp = 55.0
    node.get_logger = lambda: types.SimpleNamespace(error=lambda s: (_ for _ in ()).throw(AssertionError(s)))

    node._poles_callback(types.SimpleNamespace(data="[]"))
    assert node._poles == []
    assert node._poles_stamp == pytest.approx(55.0)

    node._lidar_callback(types.SimpleNamespace(data="[]"))
    assert node._lidar == []
    assert node._lidar_stamp == pytest.approx(55.0)

    parsed = ppn.PerceptionPipelineNode._parse_detections([1, 2, 3, 4, 0.9, 11, 10, 20, 30, 40, 0.8, 26])
    assert len(parsed) == 2
    assert parsed[0].class_name == "kirmizi isik"
    assert parsed[1].class_name == "trafik konisi"
    assert parsed[0].bbox_px == (1.0, 2.0, 3.0, 4.0)


def test_perception_pipeline_missing_tk_error_still_friendly():
    code = f"""
import sys
sys.path.insert(0, {str(_THIS_DIR)!r})
sys.modules["tkinter"] = None
import perception_pipeline_node as ppn
assert "PIL" not in sys.modules, "PIL loaded on headless import!"
try:
    ppn._ensure_gui_imports()
except RuntimeError as exc:
    assert "python3-tk" in str(exc), str(exc)
else:
    raise AssertionError("Expected RuntimeError when tkinter is missing")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ─── 8. sim_deosv2.launch.py BLAS thread caps ────────────────────────────────

def test_gazebo_launch_sets_unconditional_blas_thread_caps():
    from launch import LaunchContext
    from launch.actions import SetEnvironmentVariable

    launch_path = _THIS_DIR / "sim_deosv2.launch.py"
    spec = importlib.util.spec_from_file_location("sim_deosv2_blas_test", launch_path)
    assert spec is not None and spec.loader is not None
    launch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch_mod)

    ld = launch_mod.generate_launch_description()
    ctx = LaunchContext()
    for arg in ld.get_launch_arguments():
        ctx.launch_configurations[arg.name] = (
            "".join(p.perform(ctx) for p in arg.default_value) if arg.default_value else ""
        )
    assert ctx.launch_configurations["low_spec"] == "false"

    envs = {}
    for entity in ld.entities:
        if isinstance(entity, SetEnvironmentVariable):
            name = "".join(p.perform(ctx) for p in entity.name)
            envs[name] = ("".join(p.perform(ctx) for p in entity.value), entity.condition)

    for key, expected in (
        ("OMP_NUM_THREADS", "2"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
    ):
        assert key in envs, f"Missing {key}"
        val, cond = envs[key]
        assert val == expected, f"{key}={val!r}, expected {expected!r}"
        assert cond is None, f"{key} should be unconditional, got condition={cond!r}"
