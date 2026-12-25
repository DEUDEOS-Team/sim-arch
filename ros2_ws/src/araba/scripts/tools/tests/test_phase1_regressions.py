#!/usr/bin/env python3
"""Faz 1 (K-01..K-08) hata düzeltmeleri için regresyon testleri."""
import json
import math
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, Float32, Float32MultiArray, String


class _Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class _Log:
    def info(self, *a, **k): pass
    def warn(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def error(self, *a, **k): pass


def _param(val):
    return types.SimpleNamespace(value=val)


def test_k01_sign_class_alignment():
    from camera_perception_node import CLASS_NAMES as CAM_CLS
    from perception_pipeline_node import CLASS_NAMES as PIPE_CLS
    from traffic_sign_logic import SignClass, SignDetection, TrafficSignLogic

    assert CAM_CLS[0] == SignClass.ROUNDABOUT
    assert CAM_CLS[1] == SignClass.STOP
    assert CAM_CLS[17] == SignClass.KEEP_RIGHT
    assert PIPE_CLS == CAM_CLS

    # Hem kanonik hem ham ASCII isimler tetiklenmeli
    for stop_name, right_name, rb_name in (
        (SignClass.STOP, SignClass.KEEP_RIGHT, SignClass.ROUNDABOUT),
        ("dur tabelasi", "sagdan gidin", "ada etrafinda donunuz"),
    ):
        logic = TrafficSignLogic()
        for i in range(3):
            st = logic.update(
                [
                    SignDetection(stop_name, 0.9, (0, 0, 20, 20), 4.0),
                    SignDetection(right_name, 0.9, (30, 0, 50, 20), 6.0),
                    SignDetection(rb_name, 0.9, (60, 0, 80, 20), 6.0),
                ],
                now=100.0 + i * 0.1,
            )
        assert st.must_stop_soon is True
        assert st.turn_permissions.forced_direction in ("pass_right", "roundabout")


def test_k02_parking_logic_states():
    from parking_logic import (
        PARK_CONFIRM_FRAMES,
        ParkingDetection,
        ParkingLogic,
        ParkPhase,
        ParkType,
    )

    logic = ParkingLogic()
    far = ParkingDetection(bbox_px=(600, 300, 680, 400), confidence=0.9, parking_allowed=True, estimated_distance_m=12.0)
    st = logic.update([far])
    assert st.phase == ParkPhase.WAITING
    assert st.complete is False

    # Yaklaşma -> hizalama -> manevra (ileri, ters değil) -> park
    mid = ParkingDetection(bbox_px=(600, 300, 680, 400), confidence=0.9, parking_allowed=True, estimated_distance_m=2.8)
    st = logic.update([mid])
    assert st.phase in (ParkPhase.ALIGNING, ParkPhase.MANEUVERING)
    st = logic.update([mid])
    assert st.phase == ParkPhase.MANEUVERING
    assert st.reverse is False  # 2.8m > 2.5m iken ileri yaklaşmalı

    too_close = ParkingDetection(bbox_px=(600, 300, 680, 400), confidence=0.9, parking_allowed=True, estimated_distance_m=0.8)
    st = logic.update([too_close])
    assert st.reverse is True

    parked = ParkingDetection(bbox_px=(600, 300, 680, 400), confidence=0.9, parking_allowed=True, estimated_distance_m=2.0)
    for _ in range(PARK_CONFIRM_FRAMES):
        st = logic.update([parked])
    assert st.complete is True
    assert st.phase == ParkPhase.PARKED

    # Paralel park akışı
    plogic = ParkingLogic()
    pdet = ParkingDetection(
        bbox_px=(600, 300, 680, 400),
        confidence=0.9,
        park_type=ParkType.PARALLEL,
        parking_allowed=True,
        estimated_distance_m=2.0,
    )
    saw_reverse = False
    for _ in range(45 + PARK_CONFIRM_FRAMES):
        pst = plogic.update([pdet])
        if pst.reverse:
            saw_reverse = True
        if pst.complete:
            break
    assert saw_reverse is True
    assert pst.complete is True


def test_k03_speed_controller_timeout_floor_and_reverse():
    from speed_controller_node import SAFE_SPEED_RATIO, SpeedControllerNode

    n = object.__new__(SpeedControllerNode)
    n._start_delay = 0.0
    n._start_time = time.time() - 5.0
    n._raw_twist = Twist()
    n._raw_twist.linear.x = 3.5
    n._raw_twist.angular.z = 0.0
    n._raw_cmd_time = time.time()
    n._light_speed_cap = 1.0
    n._light_must_stop = False
    n._light_time = time.time()
    n._sign_speed_cap = 1.0
    n._sign_must_stop = False
    n._sign_time = time.time()
    n._obs_speed_cap = 1.0
    n._obs_emergency = False
    n._obs_behavior = "clear"
    n._obs_avoid_dir = None
    n._obs_time = 0.0  # obs_ok == False (timeout)
    n._pub_cmd = _Pub()
    n._pub_state = _Pub()
    n.get_logger = lambda: _Log()

    n._control_loop()
    cmd = n._pub_cmd.msgs[-1]
    assert abs(cmd.linear.x - 3.5 * SAFE_SPEED_RATIO) < 1e-6  # MIN_SPEED=1.94 ezmemeli

    # Geri viteste hız büyüklüğü korunmalı (-0.45 m/s -> -2.0 m/s'ye sıçramaz)
    n._obs_time = time.time()
    n._raw_twist.linear.x = -0.45
    n._control_loop()
    assert abs(n._pub_cmd.msgs[-1].linear.x + 0.45) < 1e-6


def test_k04_pipeline_lidar_only_tracker_and_pole():
    from decision_arbiter import DecisionArbiter
    from obstacle_logic import ObstacleLogic
    from perception_pipeline_node import POLE_CAM_CX_PX, POLE_CAM_FX_PX, POLE_CAM_X_OFF_M, PerceptionPipelineNode
    from sensors.types import StereoBbox
    from traffic_light_logic import TrafficLightLogic
    from traffic_sign_logic import TrafficSignLogic

    pp = object.__new__(PerceptionPipelineNode)
    pp.LIDAR_TIMEOUT_S = 1.0
    pp.STEREO_TIMEOUT_S = 1.0
    pp._enable_slalom = False
    pp._traffic_light_logic = TrafficLightLogic()
    pp._traffic_sign_logic = TrafficSignLogic()
    pp._obstacle_logic = ObstacleLogic()
    pp._decision_arbiter = DecisionArbiter()
    pp._last_light_state = None
    pp._last_sign_state = None
    pp._last_obstacle_state = None
    pp._last_park_state = None
    pp._park_mode = False
    pp._last_perception_frame = None
    pp._vehicle_speed_mps = 1.0
    pp._imu_heading_deg = None
    pp._lidar = []
    pp._lidar_stamp = 0.0
    pp._poles = []
    pp._poles_stamp = 0.0
    pp._stereo_bboxes = []
    pp._stereo_stamp = 0.0
    pp._last_fusion_mono = 0.0
    pp._last_detection_time = None
    pp._detection_count = 0
    pp._frame_count = 0
    pp.get_logger = lambda: _Log()

    # İki farklı LiDAR engeli (ikisi de bbox_px=null): çift sayılmamalı ve ayrı track ID almalı
    lidar_msg = String(data=json.dumps([
        {"kind": "cone", "confidence": 0.8, "distance_m": 5.0, "lateral_m": 0.2, "bbox_px": None},
        {"kind": "cone", "confidence": 0.8, "distance_m": 12.0, "lateral_m": -0.5, "bbox_px": None},
    ]))
    for _ in range(3):
        pp._lidar_callback(lidar_msg)
    assert len(pp._obstacle_logic._safety.tracker._tracks) == 2
    assert pp._last_obstacle_state is not None
    assert pp._last_obstacle_state.closest_obstacle_m == 5.0

    # Park modu kapalıyken de dur tabelasına LiDAR direk mesafesi atanmalı
    pp._poles = [{"distance_m": 4.2, "lateral_m": -2.0, "z_max_m": 2.2}]
    pp._poles_stamp = time.monotonic()
    u_sign = POLE_CAM_CX_PX - POLE_CAM_FX_PX * (-2.0) / (4.2 + POLE_CAM_X_OFF_M)
    det_msg = Float32MultiArray(data=[u_sign - 10, 200.0, u_sign + 10, 250.0, 0.9, 1.0])
    pp._detections_callback(det_msg)
    assert len(pp._last_perception_frame.sign_dets) == 1
    assert abs(pp._last_perception_frame.sign_dets[0].estimated_distance_m - 4.2) < 0.01


def test_k05_autonomous_control_lane_lost_scale():
    from autonomous_control_node import AutonomousControlNode

    n = object.__new__(AutonomousControlNode)
    n.cam_w = 1280.0
    n.speed_scale = 4.0
    n.wheel_base = 1.675
    n.steer_limit = 0.5236
    n.kp = 0.8
    n.max_angle = 30.0
    n.last_valid_steer = 0.8
    n.last_valid_throttle = 0.5
    n.last_lane_time = time.perf_counter()
    n.LANE_LOST_PATIENCE = 1.0
    n.steer_alpha = 0.3
    n.throttle_alpha = 0.2
    n.pub_target_angle = _Pub()
    n.pub_throttle = _Pub()
    n.pub_cmd_vel = _Pub()
    n.get_logger = lambda: _Log()

    n.run_control_algorithm([])
    assert abs(n.pub_target_angle.msgs[-1].data - (-0.8 * 30.0)) < 1e-4


def test_k06_mission_planning_fixes():
    from mission_manager import MissionManager
    from mission_planning_node import MissionPlanningNode
    from waypoint_manager import GpsPosition, MissionPlan, MissionPoint, TaskType

    # 1) MissionManager izole park seçenekleri
    park_pt = MissionPoint(0, 0, "p", 40.79, 29.51, TaskType.PARK, None, 1.0, 5.0)
    next_pt = MissionPoint(1, 1, "end", 40.791, 29.51, TaskType.CHECKPOINT, None, 1.0, 5.0)
    mgr_auto = MissionManager(MissionPlan([park_pt, next_pt]), park_require_complete_signal=False)
    st, dec = mgr_auto.update(GpsPosition(40.79, 29.51, 0.0), now_s=10.0)
    assert dec.park_mode is False
    assert st.current_task == TaskType.CHECKPOINT

    mgr_no_to = MissionManager(MissionPlan([park_pt, next_pt]), park_timeout_s=0.0)
    _, dec = mgr_no_to.update(GpsPosition(40.79, 29.51, 0.0), now_s=0.0)
    _, dec = mgr_no_to.update(GpsPosition(40.79, 29.51, 0.0), now_s=500.0)
    assert dec.speed_cap_ratio > 0.0

    # 2) _final_odom_cb CONTROL_STEP_M + NaN koruması + _tunnel_passed
    mp = object.__new__(MissionPlanningNode)
    mp._datum_lat_deg = 40.7899
    mp._datum_lon_deg = 29.5089
    mp._m_per_deg_lat = 111000.0
    mp._m_per_deg_lon = 84000.0
    mp._heading_is_enu = True
    mp._heading_offset = 0.0
    mp._heading_deg = 0.0
    mp._last_ctrl_xy = (0.0, 0.0)
    mp._final_odom_stamp = 0.0
    mp._gps_stamp = 0.0
    mp._manager = None
    mp._tunnel_mandatory = True
    mp._tunnel_edges = {(1, 2)}
    mp._tunnel_nodes = {1, 2}
    mp._tunnel_entered = False
    mp._tunnel_passed = False
    mp._turn_active = False
    mp._turn_suppress_priority = False
    mp._maneuver_active = False
    mp._prev_graph_node = None
    mp._route_graph = None
    mp._pub_steer = _Pub()
    mp._pub_speed = _Pub()
    mp._pub_task = _Pub()
    mp._pub_arrived = _Pub()
    mp._pub_park_mode = _Pub()
    mp._pub_park_remaining = _Pub()
    mp._pub_turn_active = _Pub()
    mp._pub_maneuver = _Pub()
    mp.get_parameter = lambda name: _param("final_odom")

    # NaN GPS yok sayılmalı
    bad_gps = NavSatFix()
    bad_gps.latitude = float("nan")
    bad_gps.longitude = 29.5089
    mp._gps_cb(bad_gps)
    assert mp._gps_stamp == 0.0

    # Odom adım>=0.25m olduğunda _step_control tetiklenmeli
    odom = Odometry()
    odom.pose.pose.position.x = 0.5
    odom.pose.pose.position.y = 0.0
    odom.pose.pose.orientation.w = 1.0
    mp._final_odom_cb(odom)
    assert len(mp._pub_steer.msgs) == 1


def test_k07_vehicle_controller_partial_topic():
    from vehicle_controller_node import VehicleControllerNode

    vc = object.__new__(VehicleControllerNode)
    vc._wheel_base = 1.675
    vc._steer_limit = 0.5236
    vc._max_speed = 3.0
    vc._fallback_speed = 1.95
    vc._lane_twist = Twist()
    vc._lane_cmd_stamp = 0.0
    vc._lane_seen_stamp = 0.0
    vc._plan_steer = 0.0
    vc._plan_speed = 0.0
    vc._plan_steer_stamp = 0.0
    vc._plan_speed_stamp = 0.0
    vc._ovr_active = False
    vc._ovr_steer = 0.0
    vc._ovr_speed_cap = 1.0
    vc._ovr_reverse = False
    vc._fusion_stamp = 0.0
    vc._turn_active = False
    vc._turn_stamp = 0.0
    vc._maneuver_active = False
    vc._maneuver_stamp = 0.0
    vc._mode = ""
    vc._avoid_steer = 0.0
    vc._avoid_stamp = 0.0
    vc._avoid_log_t = 0.0
    vc._pub_cmd = _Pub()
    vc.get_logger = lambda: _Log()
    params = {
        "lane_lost_patience_s": 1.2,
        "lane_cmd_timeout_s": 0.5,
        "plan_timeout_s": 5.0,
        "fusion_timeout_s": 1.0,
        "turn_active_timeout_s": 1.0,
        "maneuver_active_timeout_s": 1.0,
        "avoid_steer_timeout_s": 1.0,
        "default_plan_speed_ratio": 1.0,
    }
    vc.get_parameter = lambda k: _param(params[k])

    vc._plan_steer_cb(Float32(data=0.5))
    vc._tick()
    cmd = vc._pub_cmd.msgs[-1]
    assert vc._mode == "PLAN"
    assert cmd.linear.x == 1.95
    assert cmd.angular.z < 0.0


def test_k08_algorithm_subtle_fixes():
    from avoidance_node import AvoidanceNode
    from decision_arbiter import Candidate, DecisionArbiter, LaneBounds, ReasonCode
    from gap_avoid_logic import GapAvoidConfig, GapAvoidState, GapObstacle, plan_offset
    from obstacle_logic import ObstacleDetection, ObstacleKind, ObstacleLogic, classify_obstacle
    from traffic_light_logic import LightColor, LightDetection, TrafficLightLogic

    # 1) DecisionArbiter işaret uyumu: sağ steer (>0) sağ şeride (-0.6) kıyaslanır
    arb = DecisionArbiter()
    asym_lane = LaneBounds(left_y_m=2.0, right_y_m=-0.4, margin_m=0.1)  # sağ çok dar (lo=-0.3), sol geniş
    dec = arb.arbitrate(
        candidates=[Candidate(name="static_avoid", steer_override=0.8, reasons=[ReasonCode.STATIC_AVOID])],
        lane=asym_lane,
    )
    assert ReasonCode.LANE_CLAMP_AVOIDANCE in dec.reasons
    assert dec.steer_override < 0.8

    # 2) ObstacleLogic: vehicle sınıfı + AVOID_DYNAMIC_AFTER_STOP + statik yön değişimi
    assert classify_obstacle("vehicle") == ObstacleKind.VEHICLE
    ol = ObstacleLogic()
    for i in range(6):
        st = ol.update(
            [ObstacleDetection("pedestrian", 0.9, (600, 300, 680, 420), 4.0, 0.5)],
            now=100.0 + i * 0.2,
        )
    assert st.dynamic_avoid_active is True
    assert st.speed_cap_ratio == 0.2

    ol2 = ObstacleLogic()
    for i in range(9):
        st2 = ol2.update(
            [ObstacleDetection("cone", 0.9, (600, 300, 680, 420), 6.0, 0.5)],
            now=100.0 + i * 0.1,
        )
    assert st2.avoidance_direction == "right"
    # Karşı tarafta daha yakın engel gelince (eski taraf da hâlâ görünürken) yön değişebilmeli
    for j in range(3):
        st2 = ol2.update(
            [
                ObstacleDetection("cone", 0.9, (600, 300, 680, 420), 6.0, 0.5),
                ObstacleDetection("cone", 0.9, (200, 300, 280, 420), 4.5, -0.5),
            ],
            now=101.0 + j * 0.1,
        )
    assert st2.avoidance_direction == "left"

    # 3) TrafficLightLogic: kırmızı -> yeşil anında geçiş (1.5 s gecikme yok)
    tl = TrafficLightLogic()
    for i in range(3):
        tl.update([LightDetection(LightColor.RED, 0.9, (600, 200, 640, 260), 10.0)], now=10.0 + i * 0.1)
    for i in range(3):
        st_g = tl.update([LightDetection(LightColor.GREEN, 0.9, (600, 200, 640, 260), 10.0)], now=10.3 + i * 0.1)
    assert st_g.active_color == LightColor.GREEN
    assert st_g.can_go is True

    # 4) gap_avoid_logic band_half_width_m + AvoidanceNode seq gating
    cfg_narrow = GapAvoidConfig(band_half_width_m=1.0)
    st_gap = plan_offset(
        [GapObstacle(6.0, -0.5, 0.5)],
        GapAvoidState(offset_m=0.0),
        0.5,
        cfg_narrow,
        measured_offset_m=0.0,
    )
    assert abs(st_gap.offset_m) <= 1.0 + 1e-9

    av = object.__new__(AvoidanceNode)
    av._tracks = []
    av._obstacles = [GapObstacle(5.0, -0.2, 0.2)]
    av._obstacles_stamp = 100.0
    av._obstacles_seq = 1
    av._last_confirmed_seq = -1
    av._confirmed_obstacles = []
    av._map_stamp = 0.0
    av._lane_stamp = 0.0
    av._map_offset = 1.2
    av._measured_offset = None
    av._lane_warned = True
    av._stale_warned = False
    av._last_reason = ""
    av._last_tick = 99.9
    av._cfg = GapAvoidConfig()
    av._state = GapAvoidState()
    av._now = lambda: 100.05
    av._pub_steer = _Pub()
    av._pub_offset = _Pub()
    av._pub_debug = _Pub()
    av.get_logger = lambda: _Log()

    # Aynı seq ile 4 tick -> çoğunluk filtresi (5) henüz onaylamamalı
    for _ in range(4):
        av._tick()
    assert av._tracks[0]["hist"] == [True]


if __name__ == "__main__":
    test_k01_sign_class_alignment()
    test_k02_parking_logic_states()
    test_k03_speed_controller_timeout_floor_and_reverse()
    test_k04_pipeline_lidar_only_tracker_and_pole()
    test_k05_autonomous_control_lane_lost_scale()
    test_k06_mission_planning_fixes()
    test_k07_vehicle_controller_partial_topic()
    test_k08_algorithm_subtle_fixes()
    print("ALL PHASE 1 REGRESSION TESTS PASSED")
