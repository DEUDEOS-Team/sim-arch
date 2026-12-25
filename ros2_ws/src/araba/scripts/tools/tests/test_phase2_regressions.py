#!/usr/bin/env python3
"""Faz 2 altyapı, projeksiyon, odom, kamera ön-işleme ve URDF/SDF regresyon testleri."""
import ast
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

_TESTS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _TESTS_DIR.parents[1]
_PKG_DIR = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, NavSatFix


class _Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class _Log:
    def __init__(self):
        self.infos = []

    def info(self, msg, *a, **k):
        self.infos.append(str(msg))

    def warn(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass


class _Bcast:
    def __init__(self):
        self.transforms = []

    def sendTransform(self, t):
        self.transforms.append(t)


def test_wgs84_geo_utils_roundtrip_and_base_to_center():
    from geo_utils import (
        BASE_TO_CENTER_Y,
        base_to_center_xy,
        enu_to_ll,
        ll_to_enu_m,
        wgs84_meters_per_deg,
    )

    lat0, lon0 = 40.7899, 29.5089
    m_lat, m_lon = wgs84_meters_per_deg(lat0)
    assert m_lat > 110900.0 and m_lon > 84000.0

    for ex, ny in [(45.31, 16.0), (-38.53, -0.91), (0.0, -77.5)]:
        lat, lon = enu_to_ll(ex, ny, lat0, lon0)
        ex2, ny2 = ll_to_enu_m(lat, lon, lat0, lon0)
        assert abs(ex2 - ex) < 1e-6
        assert abs(ny2 - ny) < 1e-6

    # yaw=0 (Doğu): sol birim vektörü +Y (Kuzey) -> merkez (0, -0.675)
    cx, cy = base_to_center_xy(10.0, 20.0, 0.0)
    assert abs(cx - 10.0) < 1e-9
    assert abs(cy - (20.0 + BASE_TO_CENTER_Y)) < 1e-9

    # yaw=pi/2 (Kuzey): sol birim vektörü -X (Batı) -> merkez x = +0.675
    cx2, cy2 = base_to_center_xy(10.0, 20.0, math.pi / 2.0)
    assert abs(cx2 - (10.0 - BASE_TO_CENTER_Y)) < 1e-9
    assert abs(cy2 - 20.0) < 1e-9


def test_final_odom_z_anchor_covariance_tf_and_gps_fallback():
    from final_odom_node import FinalOdomNode
    from geo_utils import BASE_TO_CENTER_Y, enu_to_ll, wgs84_meters_per_deg

    now_box = [100.0]
    node = object.__new__(FinalOdomNode)
    node._clock = None
    node._now_s = lambda: now_box[0]
    node._sx, node._sy, node._sz, node._syaw = 45.31, 16.0, 0.10, math.pi / 2.0
    node._cos = math.cos(node._syaw)
    node._sin = math.sin(node._syaw)
    node._qs_z = math.sin(node._syaw / 2.0)
    node._qs_w = math.cos(node._syaw / 2.0)
    node._lat0_deg, node._lon0_deg, node._alt0 = 40.7899, 29.5089, 30.0
    node._m_per_deg_lat, node._m_per_deg_lon = wgs84_meters_per_deg(node._lat0_deg)
    node._gps_ox, node._gps_oy, node._gps_oz = -0.81835, BASE_TO_CENTER_Y, 0.0265
    node._gps_timeout_s = 2.5
    node._frame_id = "map"
    node._odom_frame_id = "odom"
    node._child_frame_id = "base_link"
    node._odom = None
    node._gps = None
    node._gps_stamp = -float("inf")
    node._gps_anchor = None
    node._imu = None
    node._pub = _Pub()
    node._tf_broadcaster = _Bcast()

    # 1) İlk fix öncesi /odom yedeği
    od = Odometry()
    od.pose.pose.position.x = 2.0  # spawn ileri (+Kuzey)
    od.pose.pose.orientation.w = 1.0
    od.twist.twist.linear.x = 1.5
    node._odom_cb(od)
    node._tick()
    m0 = node._pub.msgs[-1]
    assert m0.header.frame_id == "map"
    assert abs(m0.pose.pose.position.x - 45.31) < 1e-4
    assert abs(m0.pose.pose.position.y - 18.0) < 1e-4
    assert m0.pose.covariance[0] > 0.0 and m0.twist.covariance[0] > 0.0

    # 2) GPS geldi: Z sıçraması olmamalı (30m datum + gps_oz düşülür)
    c, s = math.cos(node._syaw), math.sin(node._syaw)
    ant_x = 50.0 + c * node._gps_ox - s * node._gps_oy
    ant_y = 25.0 + s * node._gps_ox + c * node._gps_oy
    glat, glon = enu_to_ll(ant_x, ant_y, node._lat0_deg, node._lon0_deg)
    gps = NavSatFix()
    gps.latitude = glat
    gps.longitude = glon
    gps.altitude = 30.28 + node._gps_oz
    gps.position_covariance[0] = 0.09
    gps.position_covariance[4] = 0.09
    imu = Imu()
    imu.orientation.w = 1.0
    node._imu_cb(imu)
    node._gps_cb(gps)
    node._tick()
    m1 = node._pub.msgs[-1]
    assert abs(m1.pose.pose.position.x - 50.0) < 1e-3
    assert abs(m1.pose.pose.position.y - 25.0) < 1e-3
    assert abs(m1.pose.pose.position.z - 0.28) < 1e-3  # 30 m sıçrama yok
    assert node._tf_broadcaster.transforms[-1].header.frame_id == "map"
    assert node._tf_broadcaster.transforms[-1].child_frame_id == "odom"

    # 3) GPS 3s kesildi (> 2.5s): son GPS çapasından /odom delta (+3 m ileri -> +Y) devam etmeli
    now_box[0] = 103.5
    od2 = Odometry()
    od2.pose.pose.position.x = 5.0  # çapadaki x=2.0'a göre +3.0 m
    od2.pose.pose.orientation.w = 1.0
    node._odom_cb(od2)
    node._tick()
    m2 = node._pub.msgs[-1]
    assert abs(m2.pose.pose.position.x - 50.0) < 1e-2
    assert abs(m2.pose.pose.position.y - 28.0) < 1e-2


def test_lidar_obstacle_early_gps_and_log_cluster_offset():
    from geo_utils import BASE_TO_CENTER_Y, enu_to_ll
    from lidar_obstacle_node import LidarObstacleNode

    lo = object.__new__(LidarObstacleNode)
    lo._clock = None
    t = [0.5]  # use_sim_time başlangıcı t=0.5s (< 2.0s)
    lo._now = lambda: t[0]
    lo._pose_xy = None
    lo._pose_yaw = 0.0
    lo._pose_stamp = -float("inf")
    lo._diag_stamp = -float("inf")
    lo._datum_lat = 40.7899
    lo._datum_lon = 29.5089
    lo._lidar_off = np.array([-1.1873, BASE_TO_CENTER_Y])
    lo._seg_a = None
    lo._dist_to_road_m = lambda w: 0.0
    logger = _Log()
    lo.get_logger = lambda: logger

    gps = NavSatFix()
    gps.latitude, gps.longitude = enu_to_ll(10.0, 20.0, lo._datum_lat, lo._datum_lon)
    lo._gps_cb(gps)
    assert lo._pose_xy is not None
    assert abs(lo._pose_xy[0] - 10.0) < 1e-4 and abs(lo._pose_xy[1] - 20.0) < 1e-4

    # _log_cluster _lidar_off eklemeli: pose=(10, 20), yaw=0, cl_xy=(6.1873, 0.675) -> dunya=(15.0, 20.0)
    cl = np.array([[6.1873, 0.675], [6.1873, 0.675]])
    lo._log_cluster(cl, True, True, False)
    assert logger.infos
    assert "dunya=(15.0,20.0)" in logger.infos[-1]


def test_mission_planning_base_link_to_center_offset():
    from geo_utils import BASE_TO_CENTER_Y, ll_to_enu_m, wgs84_meters_per_deg
    from mission_planning_node import MissionPlanningNode

    mp = object.__new__(MissionPlanningNode)
    mp._clock = None
    mp._datum_lat_deg = 40.7899
    mp._datum_lon_deg = 29.5089
    mp._base_to_center_y = BASE_TO_CENTER_Y
    mp._m_per_deg_lat, mp._m_per_deg_lon = wgs84_meters_per_deg(mp._datum_lat_deg)
    mp._heading_is_enu = True
    mp._heading_offset = 0.0
    mp._heading_deg = 0.0
    mp._last_ctrl_xy = None
    mp._final_odom_stamp = -float("inf")
    mp._manager = None
    mp._turn_active = False
    mp._turn_suppress_priority = False
    mp._maneuver_active = False
    mp._pub_steer = _Pub()
    mp._pub_speed = _Pub()
    mp._pub_task = _Pub()
    mp._pub_arrived = _Pub()
    mp._pub_park_mode = _Pub()
    mp._pub_park_remaining = _Pub()
    mp._pub_turn_active = _Pub()
    mp._pub_maneuver = _Pub()
    mp.get_parameter = lambda k: SimpleNamespace(value="final_odom")

    odom = Odometry()
    odom.pose.pose.position.x = 45.31
    odom.pose.pose.position.y = 16.0
    # yaw = pi/2 (+Y Kuzey): base_link merkezin 0.675m solunda (-X), merkez x = 45.31 + 0.675 = 45.985
    odom.pose.pose.orientation.z = math.sin(math.pi / 4.0)
    odom.pose.pose.orientation.w = math.cos(math.pi / 4.0)
    mp._final_odom_cb(odom)
    ex, ny = ll_to_enu_m(mp._odom_lat, mp._odom_lon, mp._datum_lat_deg, mp._datum_lon_deg)
    assert abs(ex - (45.31 - BASE_TO_CENTER_Y)) < 1e-4
    assert abs(ny - 16.0) < 1e-4


def test_camera_perception_letterbox_conf_and_no_stale_republish():
    from camera_perception_node import CameraPerceptionNode, IMG_SIZE

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad_l, pad_t = CameraPerceptionNode._letterbox(frame, IMG_SIZE)
    assert padded.shape == (640, 640, 3)
    assert abs(scale - 0.5) < 1e-9
    assert pad_l == 0 and pad_t == 140

    # Sahte YOLO çıktısı: (1, 33, 2)
    out = np.zeros((1, 33, 2), dtype=np.float32)
    # Aday 0: merkez (320, 320), boy 40x40 -> orijinalde (640, 360), boy 80x80 -> [600,320,680,400], skor 0.55
    out[0, :4, 0] = [320.0, 320.0, 40.0, 40.0]
    out[0, 4 + 1, 0] = 0.55
    # Aday 1: merkez (160, 220), boy 20x20 -> orijinalde (320, 160), boy 40x40 -> [300,140,340,180], skor 0.85
    out[0, :4, 1] = [160.0, 220.0, 20.0, 20.0]
    out[0, 4 + 11, 1] = 0.85

    bboxes_hi, scores_hi, cls_hi = CameraPerceptionNode._postprocess(
        out, 1280, 720, conf_thresh=0.70, scale=scale, pad_left=pad_l, pad_top=pad_t
    )
    assert len(bboxes_hi) == 1
    assert int(cls_hi[0]) == 11
    assert abs(float(scores_hi[0]) - 0.85) < 1e-5
    assert list(bboxes_hi[0]) == [300, 140, 340, 180]

    bboxes_lo, _, _ = CameraPerceptionNode._postprocess(
        out, 1280, 720, conf_thresh=0.40, scale=scale, pad_left=pad_l, pad_top=pad_t
    )
    assert len(bboxes_lo) == 2
    assert list(bboxes_lo[0]) == [300, 140, 340, 180]
    assert list(bboxes_lo[1]) == [600, 320, 680, 400]

    # process_every_n=3 iken atlanan 2 karede yayın yapılmamalı
    cp = object.__new__(CameraPerceptionNode)
    cp._frame_count = 0
    cp._process_every_n = 3
    cp._show_window = False
    cp._last_dets = [1.0, 2.0, 3.0, 4.0, 0.9, 1.0]
    cp._last_vis = frame
    cp._bridge = SimpleNamespace(
        imgmsg_to_cv2=lambda m, enc: frame,
        cv2_to_imgmsg=lambda im, enc: SimpleNamespace(header=SimpleNamespace(stamp=None)),
    )
    inf_calls = [0]

    def _fake_inf(_f):
        inf_calls[0] += 1
        return True

    cp._run_inference = _fake_inf
    cp._pub_dets = _Pub()
    cp._pub_vis = _Pub()
    dummy_msg = SimpleNamespace(header=SimpleNamespace(stamp="s"))
    cp._image_callback(dummy_msg)
    cp._image_callback(dummy_msg)
    assert inf_calls[0] == 0 and len(cp._pub_dets.msgs) == 0
    cp._image_callback(dummy_msg)
    assert inf_calls[0] == 1 and len(cp._pub_dets.msgs) == 1


def test_urdf_sdf_ekf_and_teleop_phase2_invariants():
    # 1) URDF xacro: lowpoly, child_frame_id=base_footprint, wheel_separation=1.351, low_spec oranları
    urdf_path = _PKG_DIR / "urdf" / "araba.urdf"
    xml_hi = subprocess.check_output(["xacro", str(urdf_path), "low_spec:=false"], text=True)
    xml_lo = subprocess.check_output(["xacro", str(urdf_path), "low_spec:=true"], text=True)
    root_hi = ET.fromstring(xml_hi)
    root_lo = ET.fromstring(xml_lo)

    assert "base_link_lowpoly.STL" in xml_hi
    assert "<wheel_separation>1.351</wheel_separation>" in xml_hi
    assert "<child_frame_id>base_footprint</child_frame_id>" in xml_hi
    # 6 link ağır STL collision kalmamalı
    for link in root_hi.findall("link"):
        for col in link.findall("collision"):
            assert col.find("geometry/mesh") is None, f"{link.attrib['name']} still uses mesh collision"

    bf_joint = next(j for j in root_hi.findall("joint") if j.attrib["name"] == "base_footprint_joint")
    assert bf_joint.find("origin").attrib["xyz"] == "0 0 0.18"
    assert "<update_rate>20</update_rate>" in xml_hi and "<update_rate>10</update_rate>" in xml_lo
    assert "<samples>2118</samples>" in xml_hi and "<samples>1059</samples>" in xml_lo

    # 2) EKF config
    ekf_cfg = yaml.safe_load((_PKG_DIR / "config" / "ekf.yaml").read_text(encoding="utf-8"))
    ep = ekf_cfg["ekf_filter_node"]["ros__parameters"]
    np_cfg = ekf_cfg["navsat_transform"]["ros__parameters"]
    assert ep["world_frame"] == "map" and ep["publish_tf"] is True
    assert ep["imu0_differential"] is True and ep["imu0_relative"] is False
    assert ep["odom1_differential"] is True
    assert np_cfg["magnetic_declination_radians"] == 0.0 and np_cfg["yaw_offset"] == 0.0

    # 3) keyboard_teleop pynput içermemeli
    kt_src = (_SCRIPTS_DIR / "keyboard_teleop.py").read_text(encoding="utf-8")
    tree = ast.parse(kt_src)
    mods = {
        alias.name if isinstance(n, ast.Import) else n.module
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for alias in (n.names if isinstance(n, ast.Import) else [SimpleNamespace(name=n.module)])
    }
    assert "pynput" not in mods and "termios" in mods

    # 4) traffic_cone static & TrafficLightPlugin model-özel topic
    cone_sdf = (_PKG_DIR / "models" / "traffic_cone" / "model.sdf").read_text(encoding="utf-8")
    assert "<static>true</static>" in cone_sdf
    tl_cc = (_PKG_DIR / "models" / "traffic_light" / "TrafficLightPlugin.cc").read_text(encoding="utf-8")
    assert "green_duration" in tl_cc and "/traffic_light/state" in tl_cc
    assert 'HasElement("topic")' in tl_cc
