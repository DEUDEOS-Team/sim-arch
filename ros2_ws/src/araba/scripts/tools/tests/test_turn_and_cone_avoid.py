#!/usr/bin/env python3
"""Regresyon testleri: keskin L-köşe TURN önceliği, sıkışık koridor kaçınması,
VehicleController kaçınma koruması ve LiDAR cKDTree kümelemesi.
"""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32, String

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avoidance_node import AvoidanceNode  # noqa: E402
from gap_avoid_logic import GapAvoidConfig, GapAvoidState, GapObstacle, plan_offset  # noqa: E402
from lidar_obstacle_node import LidarObstacleNode  # noqa: E402
from mission_planning_node import MissionPlanningNode  # noqa: E402
from vehicle_controller_node import VehicleControllerNode  # noqa: E402


class _Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class _Log:
    def info(self, *_a, **_k):
        pass

    def warn(self, *_a, **_k):
        pass


def _make_mp_for_turn():
    n = object.__new__(MissionPlanningNode)
    n.get_logger = lambda: _Log()
    n._clock = None
    n._now_s = lambda: 100.0
    n._route_unstable_until = 0.0
    n._no_route_until = 0.0
    n._route_graph = None
    n._rb_keys = set()
    n._turn_active = False
    n._turn_suppress_priority = False
    n._turn_is_roundabout = False
    n._turn_rb_exit_idx = None
    n._turn_wp_index = None
    n._turn_path = None
    n._turn_path_origin = None
    n._turn_arc_s_exit = 0.0
    n._turn_arc_s_here = 0.0
    n._turn_engage_dist = None
    n._turn_is_right = False
    n._curve_skip_logged_idx = -1
    n._m_per_deg_lat = 111320.0
    n._m_per_deg_lon = 111320.0 * math.cos(math.radians(40.7899))
    return n


def _pt(name, north_m, east_m):
    lat0, lon0 = 40.7899, 29.5089
    return types.SimpleNamespace(
        name=name,
        lat=lat0 + north_m / 111320.0,
        lon=lon0 + east_m / (111320.0 * math.cos(math.radians(lat0))),
    )


def test_sharp_l_corner_forces_turn_priority_and_left_exit_alignment():
    # 1) Tek çıkışlı (-90° L-köşe): _is_junction False olsa da TURN önceliği zorunlu
    n = _make_mp_for_turn()
    n._is_junction = lambda _wp: False
    p0 = _pt("p0", 0.0, 45.0)
    p1 = _pt("p1", 24.0, 45.0)
    p2 = _pt("p2", 24.0, 23.0)
    n._plan_points = [p0, p1, p2]
    ws = types.SimpleNamespace(
        wp_index=1,
        distance_to_wp_m=6.0,
        current_wp=p1,
        next_wp=p2,
        bearing_error_deg=0.0,
        bearing_to_wp_deg=0.0,
    )
    n._update_turn_state(ws)
    assert n._turn_active is True
    assert n._turn_suppress_priority is False
    assert n._turn_is_right is False

    # 2) Sol dönüşte arc_done olsa bile b_err=-61° iken erken çıkılmaz; -20° iken çıkılır
    n._turn_wp_index = 1
    n._turn_arc_s_exit = 10.0
    n._turn_arc_s_here = 12.0  # arc_done == True
    ws_exit_early = types.SimpleNamespace(
        wp_index=2,
        distance_to_wp_m=19.0,
        current_wp=p2,
        next_wp=None,
        bearing_error_deg=-61.0,
        bearing_to_wp_deg=270.0,
    )
    n._update_turn_state(ws_exit_early)
    assert n._turn_active is True

    ws_exit_ok = types.SimpleNamespace(
        wp_index=2,
        distance_to_wp_m=15.0,
        current_wp=p2,
        next_wp=None,
        bearing_error_deg=-20.0,
        bearing_to_wp_deg=270.0,
    )
    n._update_turn_state(ws_exit_ok)
    assert n._turn_active is False

    # 3) Yumuşak viraj (-45°, tek çıkışlı): _turn_suppress_priority True kalır
    n2 = _make_mp_for_turn()
    n2._is_junction = lambda _wp: False
    q0 = _pt("q0", 0.0, 0.0)
    q1 = _pt("q1", 20.0, 0.0)
    q2 = _pt("q2", 34.14, -14.14)  # -45° sola
    n2._plan_points = [q0, q1, q2]
    ws_gentle = types.SimpleNamespace(
        wp_index=1,
        distance_to_wp_m=6.0,
        current_wp=q1,
        next_wp=q2,
        bearing_error_deg=0.0,
        bearing_to_wp_deg=0.0,
    )
    n2._update_turn_state(ws_gentle)
    assert n2._turn_active is True
    assert n2._turn_suppress_priority is True


def test_tight_corridor_stepped_margin_avoids_cone_and_keeps_wall_blocked():
    cfg = GapAvoidConfig()
    # engel_koni_1 + karşı şerit traffic_cone_2/3 (aralık 2.89 m)
    obs = [
        GapObstacle(distance_m=2.4, lateral_min_m=-0.62, lateral_max_m=-0.47),
        GapObstacle(distance_m=4.5, lateral_min_m=+2.15, lateral_max_m=+2.35),
        GapObstacle(distance_m=5.3, lateral_min_m=+2.05, lateral_max_m=+2.25),
    ]
    st = plan_offset(obs, GapAvoidState(), 0.1, cfg, measured_offset_m=-0.38)
    assert st.blocked is False
    assert st.reason == "avoid_left"
    assert 0.7 <= st.required_b_m <= 1.0

    # Gerçek kapalı duvar (aralık < 1.5 m) hâlâ blocked dönmeli
    wall = [GapObstacle(6.0, lat - 0.3, lat + 0.3) for lat in (-3.5, -2.1, -0.7, 0.7, 2.1, 3.5)]
    st_wall = plan_offset(wall, GapAvoidState(), 0.1, cfg, measured_offset_m=0.0)
    assert st_wall.blocked is True
    assert st_wall.reason == "blocked"


def test_vehicle_controller_avoid_protection_and_no_turn_side():
    vc = object.__new__(VehicleControllerNode)
    vc._wheel_base = 1.675
    vc._steer_limit = 0.5236
    vc._max_speed = 3.0
    vc._fallback_speed = 1.95
    vc._lane_twist = Twist()
    vc._lane_cmd_stamp = -1e9
    vc._lane_seen_stamp = -1e9
    vc._plan_steer = 0.40  # sağa çeken taban
    vc._plan_speed = 1.0
    vc._plan_steer_stamp = 100.0
    vc._plan_speed_stamp = 100.0
    vc._ovr_active = False
    vc._ovr_steer = 0.0
    vc._ovr_speed_cap = 1.0
    vc._ovr_reverse = False
    vc._fusion_stamp = -1e9
    vc._turn_active = False
    vc._turn_stamp = -1e9
    vc._maneuver_active = False
    vc._maneuver_stamp = -1e9
    vc._mode = ""
    vc._avoid_steer = -0.50  # sola kaçınma
    vc._avoid_stamp = 100.0
    vc._avoid_log_t = 0.0
    vc._avoid_no_turn_side = None
    vc._avoid_debug_stamp = -1e9
    vc._pub_cmd = _Pub()
    vc.get_logger = lambda: _Log()
    vc._now_s = lambda: 100.05
    params = {
        "lane_lost_patience_s": 1.2,
        "lane_cmd_timeout_s": 1.2,
        "plan_timeout_s": 5.0,
        "fusion_timeout_s": 1.0,
        "turn_active_timeout_s": 1.0,
        "maneuver_active_timeout_s": 1.0,
        "avoid_steer_timeout_s": 1.0,
        "default_plan_speed_ratio": 1.0,
    }
    vc.get_parameter = lambda k: types.SimpleNamespace(value=params[k])

    # 1) Karşı yöne çeken taban (+0.40) sıfırlanır -> çıktı sadece sola (-0.50)
    vc._tick()
    out_ratio = vc._twist_to_ratio(vc._pub_cmd.msgs[-1])
    assert abs(out_ratio - (-0.50)) < 1e-3

    # 2) pass modunda (avoid_steer=0) no_turn_side='right' iken sağa (+0.40) dönüş engellenir
    vc._avoid_steer_cb(Float32(data=0.0))
    vc._avoid_debug_cb(String(data=json.dumps({"no_turn_side": "right"})))
    vc._tick()
    out_ratio_pass = vc._twist_to_ratio(vc._pub_cmd.msgs[-1])
    assert out_ratio_pass <= 1e-6


def test_lidar_ckdtree_clustering():
    node = object.__new__(LidarObstacleNode)
    node._eps = 0.5
    node._min_pts = 5

    c1 = np.array([[5.0 + 0.05 * i, 0.2, 0.0] for i in range(6)], dtype=np.float32)
    c2 = np.array([[10.0, -1.5 + 0.05 * i, 0.1] for i in range(7)], dtype=np.float32)
    noise = np.array([[15.0, 2.0, 0.0], [16.5, 2.5, 0.0]], dtype=np.float32)
    pts = np.vstack([c1, noise, c2])

    clusters = node._euclidean_cluster(pts[:, :2])
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [6, 7]


def test_avoidance_node_slalom_yaw_no_deadlock():
    def make_av(obstacles, measured):
        av = object.__new__(AvoidanceNode)
        av._tracks = []
        av._obstacles = obstacles
        av._obstacles_stamp = 100.0
        av._obstacles_seq = 1
        av._last_confirmed_seq = 1
        av._confirmed_obstacles = list(obstacles)
        av._map_stamp = 100.0
        av._lane_stamp = -1e9
        av._map_offset = measured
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
        return av

    # 1) engel_koni_3 slalom çıkışı: d=7.2m, lat=[+0.73..+0.91], measured=-0.50 -> avoid_left kilitlenmemeli
    av1 = make_av([GapObstacle(distance_m=7.2, lateral_min_m=0.73, lateral_max_m=0.91)], -0.50)
    av1._tick()
    dbg1 = json.loads(av1._pub_debug.msgs[-1].data)
    assert dbg1["steer_bias"] < -0.10
    assert dbg1["no_turn_side"] is None

    # 2) Koninin yanından geçerken (pass): d=3.4m, lat=[-1.65..-1.45], measured=+0.55 -> sağa kırma kilitli
    av2 = make_av([GapObstacle(distance_m=3.4, lateral_min_m=-1.65, lateral_max_m=-1.45)], 0.55)
    av2._state = GapAvoidState(offset_m=0.55, reason="pass", active=True)
    av2._tick()
    dbg2 = json.loads(av2._pub_debug.msgs[-1].data)
    assert dbg2["steer_bias"] <= 0.0
    assert dbg2["no_turn_side"] == "right"
