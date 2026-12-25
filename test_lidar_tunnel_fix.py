#!/usr/bin/env python3
"""Tests for jpeg_dene2 lidar_obstacle_node tunnel/bridge vertical-wall fix."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

from geo_utils import BASE_TO_CENTER_Y  # noqa: E402
from lidar_obstacle_node import LidarObstacleNode  # noqa: E402


class _FakePub:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def publish(self, msg) -> None:
        self.messages.append(msg.data)


class _FakeLogger:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.errors: list[str] = []

    def info(self, text: str) -> None:
        self.infos.append(text)

    def error(self, text: str) -> None:
        self.errors.append(text)


def _make_cloud(pts_xyz: np.ndarray) -> PointCloud2:
    arr = np.asarray(pts_xyz, dtype=np.float32)
    msg = PointCloud2()
    msg.height = 1
    msg.width = int(len(arr))
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * int(len(arr))
    msg.is_dense = True
    msg.data = arr.tobytes()
    return msg


def _make_node(*, with_road_mask: bool = True) -> tuple[LidarObstacleNode, _FakePub, _FakeLogger, list[float]]:
    n = object.__new__(LidarObstacleNode)
    n._clock = None
    now_ref = [100.0]
    n._now = types.MethodType(lambda self: now_ref[0], n)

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

    n._lidar_off = np.array([-1.1873, BASE_TO_CENTER_Y], dtype=float)
    n._pose_xy = None
    n._pose_yaw = 0.0
    n._pose_stamp = -float("inf")
    n._diag_stamp = -float("inf")
    n._datum_lat = 40.7899
    n._datum_lon = 29.5089

    n._cam_off = np.array([-1.2724, BASE_TO_CENTER_Y, 0.94789], dtype=float)
    n._cam_fx = 450.0
    n._cam_fy = 450.0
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
        # Straight eastbound road segment matching 2-dogu-tunel centerline (y = 3.6)
        n._seg_a = np.array([[-15.0, 3.6]], dtype=float)
        ab = np.array([[40.0, 0.0]], dtype=float)
        n._seg_ab = ab
        n._seg_len2 = np.maximum((ab * ab).sum(axis=1), 1e-9)
    else:
        n._seg_a = None
        n._seg_ab = None
        n._seg_len2 = None

    pub = _FakePub()
    pub_poles = _FakePub()
    logger = _FakeLogger()
    n._pub = pub
    n._pub_poles = pub_poles
    n.get_logger = lambda: logger
    return n, pub, logger, now_ref


def test_column_gate_backward_compatible() -> None:
    """Existing _column_vote(cl) semantics remain intact when road_vote=None."""
    n, _, _, now_ref = _make_node(with_road_mask=False)

    sign = np.array([[8.0, -2.0], [8.03, -1.98]])
    tall_over_sign = np.array([[8.0, -2.0], [8.02, -2.01], [7.99, -1.99]])
    cone_in = np.array([[8.0, -0.8], [8.03, -0.78]])

    # 1) Off-road sign with tall points -> veto
    n._tall_xy = tall_over_sign
    assert n._column_vote(sign) is True

    # 2) In-lane cone (|lat| < 1.2) even with tall points -> protected
    n._tall_xy = np.array([[8.0, -0.8], [8.02, -0.81], [7.99, -0.79]])
    assert n._column_vote(cone_in) is False

    # 3) Recently confirmed obstacle off-lane -> protected
    n._pose_xy = np.array([0.0, 0.0])
    n._pose_stamp = 100.0
    far = np.array([[8.0, -2.0], [8.03, -1.98]])
    n._tall_xy = tall_over_sign
    n._remember_obstacle(far)
    assert n._column_vote(far) is False

    # 4) No tall points -> kept
    n._recent_obstacles = []
    n._tall_xy = None
    assert n._column_vote(sign) is False

    # 5) Stale obstacle confirmation -> vetoed again
    n._tall_xy = tall_over_sign
    n._remember_obstacle(far)
    now_ref[0] = 100.0 + n._column_confirm_hold + 0.5
    assert n._column_vote(far) is True


def test_karanlik_tunel_wall_vetoed_even_in_lane_band_and_with_cam_true() -> None:
    """Reproduces the exact karanlik_tunel deadlock: lat=-0.86, yol_mesafe~1.97, kam_oy=True."""
    n, pub, logger, _ = _make_node(with_road_mask=True)
    # Centerline y=3.6; base_link at y=3.165 puts center at y=2.49 (matching log)
    # and wall cluster at lat=-0.86 -> world y ≈ 3.165 - 0.86 - 0.675 = 1.63 (dist=1.97m)
    n._pose_xy = np.array([0.0, 3.165])
    n._pose_yaw = 0.0
    n._pose_stamp = 100.0

    # Full-white camera lane mask (kam_oy=True if evaluated)
    n._lane_mask = np.full((720, 1280), 255, dtype=np.uint8)
    n._lane_mask_stamp = 100.0

    # Low band points along tunnel right wall starting at x=1.7 (lat=-0.86)
    xs = np.linspace(1.7, 2.3, 6)
    wall_low = np.column_stack([xs, np.full_like(xs, -0.86), np.full_like(xs, -1.0)])
    # Vertical wall hits above _max_z (-0.5 < z < 0.7)
    wall_tall = np.column_stack([xs[:4], np.full(4, -0.86), np.full(4, 0.2)])
    n._tall_xy = wall_tall[:, :2]

    cl_xy = wall_low[:, :2]
    rv = n._road_vote(cl_xy)
    cv = n._camera_vote(cl_xy)
    assert rv is False
    assert cv is True
    assert n._column_vote(cl_xy, road_vote=rv) is True

    # Full callback must drop the wall before camera vote or _remember_obstacle runs
    n._tall_xy = None
    pts = np.vstack([wall_low, wall_tall])
    n._cloud_cb(_make_cloud(pts))

    assert len(pub.messages) == 1
    assert json.loads(pub.messages[0]) == []
    assert n._recent_obstacles == []
    assert any("yol_oy=False" in line and "ELENDI" in line for line in logger.infos)


def test_long_grazing_offroad_wall_fallback() -> None:
    """Long off-road wall whose centroid sits in a gap between tall points is still vetoed."""
    n, _, _, _ = _make_node(with_road_mask=True)
    n._pose_xy = np.array([0.0, 3.165])
    n._pose_yaw = 0.0
    n._pose_stamp = 100.0

    # Centroid x = 3.05 is 0.35 m (> column_radius_m=0.30) away from x=2.7 and x=3.4
    wall_xy = np.array(
        [
            [2.0, -0.86],
            [2.7, -0.86],
            [3.4, -0.86],
            [4.1, -0.86],
        ]
    )
    n._tall_xy = wall_xy.copy()
    assert n._road_vote(wall_xy) is False
    assert n._column_vote(wall_xy, road_vote=False) is True

    # Also verify subsampling works cleanly for large clusters (>16 points)
    dense_xs = np.linspace(2.0, 4.1, 60)
    dense_wall = np.column_stack([dense_xs, np.full_like(dense_xs, -0.86)])
    n._tall_xy = np.array([[2.0, -0.86], [4.1, -0.86]])
    assert n._column_vote(dense_wall, road_vote=False) is True


def test_on_road_cone_inside_tunnel_protected() -> None:
    """On-road cone (road_vote=True, |lat|<1.2) stays protected even with tall points overhead."""
    n, pub, _, _ = _make_node(with_road_mask=True)
    # Centerline y=3.6; base_link at y=4.275 puts cone at lat=-0.80 -> world y = 2.80 (dist=0.80 <= 1.45)
    n._pose_xy = np.array([0.0, 4.275])
    n._pose_yaw = 0.0
    n._pose_stamp = 100.0

    cone_xs = np.linspace(4.0, 4.2, 5)
    cone_low = np.column_stack([cone_xs, np.full_like(cone_xs, -0.80), np.full_like(cone_xs, -1.0)])
    # Suppose overhead tunnel arch or sign artifact injects tall hits directly above cone
    tall_above = np.column_stack([cone_xs[:3], np.full(3, -0.80), np.full(3, 0.2)])
    n._tall_xy = tall_above[:, :2]

    rv = n._road_vote(cone_low[:, :2])
    assert rv is True
    assert n._column_vote(cone_low[:, :2], road_vote=rv) is False

    n._tall_xy = None
    n._cloud_cb(_make_cloud(np.vstack([cone_low, tall_above])))
    assert len(pub.messages) == 1
    obs = json.loads(pub.messages[0])
    assert len(obs) == 1
    assert obs[0]["kind"] == "cone"


def test_low_cone_with_gps_drift_rescued_by_camera() -> None:
    """Low off-road cone (no tall points) with kam_oy=True is NOT vetoed by column gate."""
    n, pub, _, _ = _make_node(with_road_mask=True)
    n._pose_xy = np.array([0.0, 3.165])
    n._pose_yaw = 0.0
    n._pose_stamp = 100.0

    n._lane_mask = np.full((720, 1280), 255, dtype=np.uint8)
    n._lane_mask_stamp = 100.0

    xs = np.linspace(2.0, 2.2, 5)
    cone_low = np.column_stack([xs, np.full_like(xs, -0.80), np.full_like(xs, -1.0)])

    assert n._road_vote(cone_low[:, :2]) is False
    assert n._camera_vote(cone_low[:, :2]) is True
    assert n._column_vote(cone_low[:, :2], road_vote=False) is False

    n._cloud_cb(_make_cloud(cone_low))
    obs = json.loads(pub.messages[0])
    assert len(obs) == 1
    assert obs[0]["kind"] == "cone"


def test_on_road_elongated_low_barrier_kept() -> None:
    """On-road low barrier (span=1.6m, lat=-0.3m, road_vote=True) is kept and published as barrier."""
    n, pub, _, _ = _make_node(with_road_mask=True)
    # base_link at y=4.275 -> lat=-0.30 gives world y = 4.275 - 0.30 - 0.675 = 3.30 (dist=0.30 <= 1.45)
    n._pose_xy = np.array([0.0, 4.275])
    n._pose_yaw = 0.0
    n._pose_stamp = 100.0

    ys = np.linspace(-1.1, 0.5, 17)  # span = 1.6m (>= 1.5 -> barrier), mean lat = -0.30m
    barrier_low = np.column_stack([np.full_like(ys, 5.0), ys, np.full_like(ys, -0.9)])

    assert n._road_vote(barrier_low[:, :2]) is True
    assert n._column_vote(barrier_low[:, :2], road_vote=True) is False

    n._cloud_cb(_make_cloud(barrier_low))
    obs = json.loads(pub.messages[0])
    assert len(obs) == 1
    assert obs[0]["kind"] == "barrier"
