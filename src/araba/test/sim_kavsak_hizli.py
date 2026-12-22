#!/usr/bin/env python3
"""
Hızlı 2D Kavşak Simülatörü (Gazebo açmadan < 1 saniyede tüm kavşakları test eder).

Gerçek MissionPlanningNode kodu (_update_turn_state, _build_turn_arc,
_begin_roundabout, _turn_arc_steering) + gerçek teknofest_centerlines.geojson
üzerinde #3 sol dönüş -> döner kavşak -> #4 tünel girişi -> #5 tünel çıkışı
bacaklarını Gazebo'nun ön tekerlek gecikmesi (damping=10.0) ve LANE devriyle
birlikte simüle eder.

Kullanım (WSL):
  source /opt/ros/jazzy/setup.bash
  python3 src/araba/test/sim_kavsak_hizli.py
"""
import math
import sys
import types
from pathlib import Path

_ARABA_ROOT = Path(__file__).resolve().parents[1]
import _paths  # noqa: E402,F401

from deos_algorithms.route_graph import build_graph_from_centerlines_geojson, load_centerlines_geojson
from deos_algorithms.route_planner import route_remaining_mission_via_graph
from deos_algorithms.geojson_mission_reader import GeoJsonMissionReader
from deos_algorithms.mission_manager import MissionManager
from deos_algorithms.waypoint_manager import GpsPosition
import mission_planning_node as mpn
from mission_planning_node import MissionPlanningNode

DL, DO = 40.7899, 29.5089


def enu_to_ll(x, y):
    lat = DL + math.degrees(y / mpn.EARTH_R_M)
    lon = DO + math.degrees(x / (mpn.EARTH_R_M * math.cos(math.radians(DL))))
    return lat, lon


def ll_to_enu(lat, lon):
    x = math.radians(lon - DO) * mpn.EARTH_R_M * math.cos(math.radians(DL))
    y = math.radians(lat - DL) * mpn.EARTH_R_M
    return x, y


class SilentLog:
    def __init__(self, events):
        self.events = events

    def info(self, msg, *a, **k):
        if any(w in msg for w in ("DÖNÜŞ", "DÖNER", "VİRAJ")):
            self.events.append(msg)

    def warn(self, msg, *a, **k):
        pass

    def error(self, msg, *a, **k):
        pass


def build_node():
    data = load_centerlines_geojson(str(_ARABA_ROOT / "missions" / "teknofest_centerlines.geojson"))
    g = build_graph_from_centerlines_geojson(data)
    mission = GeoJsonMissionReader().read_file(str(_ARABA_ROOT / "missions" / "test_gorev_kavsak.geojson"))
    sign_lat, sign_lon = enu_to_ll(-36.1, 9.5)
    plan = route_remaining_mission_via_graph(
        mission, g, current_lat=sign_lat, current_lon=sign_lon, start_index=2,
        blocked_edges={(47, 38)}, fallback_to_original_on_failure=False,
    )

    events = []
    n = object.__new__(MissionPlanningNode)
    n.get_logger = lambda: SilentLog(events)
    n._plan_points = list(plan.points)
    n._route_graph = g
    n._turn_active = False
    n._turn_is_roundabout = False
    n._turn_is_right = False
    n._turn_suppress_priority = False
    n._turn_rb_exit_idx = None
    n._turn_wp_index = None
    n._turn_engage_dist = None
    n._turn_path = None
    n._turn_path_origin = None
    n._turn_arc_s_exit = 0.0
    n._turn_arc_s_here = 0.0
    n._curve_skip_logged_idx = -1
    n._route_unstable_until = 0.0
    n._no_route_until = 0.0

    # Roundabout keys & center (same as node __init__)
    n._rb_keys = set()
    by_id = {nd.id: nd for nd in g.nodes}
    for edges in g.adj.values():
        for e in edges:
            if str((e.props or {}).get("tur", "")) == "kavsak":
                for nid in (int(e.u), int(e.v)):
                    nd = by_id[nid]
                    n._rb_keys.add((round(float(nd.lat), 7), round(float(nd.lon), 7)))
    lats = [k[0] for k in n._rb_keys]
    lons = [k[1] for k in n._rb_keys]
    n._rb_center_ll = (sum(lats) / len(lats), sum(lons) / len(lons))
    return n, plan, events


def lane_p_steer(x, y, hdg, p_prev, p_cur):
    """Basit şerit-takip (LANE) yaklaşımı: yol çizgisinin 6 m ilerisine P kontrolü."""
    x0, y0 = ll_to_enu(p_prev.lat, p_prev.lon)
    x1, y1 = ll_to_enu(p_cur.lat, p_cur.lon)
    dx, dy = x1 - x0, y1 - y0
    seg = math.hypot(dx, dy)
    if seg < 1e-6:
        return 0.0
    ux, uy = dx / seg, dy / seg
    t = max(0.0, min(seg, (x - x0) * ux + (y - y0) * uy))
    tx = x0 + ux * min(seg, t + 6.0)
    ty = y0 + uy * min(seg, t + 6.0)
    des = math.degrees(math.atan2(tx - x, ty - y))
    err = mpn._angle_diff_deg(des, hdg)
    return max(-1.0, min(1.0, err / 45.0))


def run_sim(wheel_lag_s=0.55, rb_speed=1.95):
    """rb_speed: döner kavşak halkasında TURN hızı (vehicle_controller roundabout_speed_mps)."""
    n, plan, events = build_node()
    mgr = MissionManager(plan)
    # Advance past wp[0] and wp[1] so we start cleanly at (-36.35, -8.0), 8.5 m before #3 left turn
    for k_init in (0, 1):
        p = plan.points[k_init]
        mgr.update(GpsPosition(lat=p.lat, lon=p.lon, heading_deg=180.0), now_s=0.0)
    x, y, hdg = -36.35, -8.0, 180.0
    actual_steer = 0.0
    dt = 0.10

    traj = []
    for step in range(900):
        lat, lon = enu_to_ll(x, y)
        pos = GpsPosition(lat=lat, lon=lon, heading_deg=hdg)
        wp_state, _ = mgr.update(pos, now_s=step * dt)
        if wp_state.mission_complete or wp_state.wp_index >= 25:
            break

        n._update_turn_state(wp_state)

        if n._turn_active and not n._turn_suppress_priority:
            cmd = n._turn_arc_steering(pos)
            if cmd is None:
                cmd = max(-1.0, min(1.0, wp_state.bearing_error_deg / 70.0))
            base_v = rb_speed if n._turn_is_roundabout else 1.95
            v = 1.25 if abs(cmd) > 0.85 else base_v
            mode = "TURN"
        else:
            idx = wp_state.wp_index
            p_prev = plan.points[max(0, idx - 1)]
            p_cur = plan.points[idx]
            cmd = lane_p_steer(x, y, hdg, p_prev, p_cur)
            v = 2.8 if abs(cmd) < 0.25 else 2.2
            mode = "LANE"

        # Gazebo Ackermann front-wheel first-order lag (heavy wheel + damping=10.0)
        alpha = dt / max(dt, wheel_lag_s)
        actual_steer += alpha * (cmd - actual_steer)

        b_rad = math.radians(hdg)
        x += v * math.sin(b_rad) * dt
        y += v * math.cos(b_rad) * dt
        hdg = (hdg + math.degrees((v / mpn.WHEELBASE_M) * math.tan(actual_steer * mpn.MAX_STEER_RAD) * dt)) % 360.0
        traj.append((step * dt, x, y, hdg, wp_state.wp_index, mode, cmd, actual_steer))

    return traj, events, n


if __name__ == "__main__":
    # Halka hızı karşılaştırması: aynı senaryo, yalnız halkadaki TURN hızı farklı
    for _rbv in (1.95, 2.5, 3.0):
        _tr, _ev, _n = run_sim(rb_speed=_rbv)
        _cx, _cy = ll_to_enu(*_n._rb_center_ll)
        _rb = [q for q in _tr if q[1] > -19.5 and q[2] < -10.5 and q[4] <= 21]
        if _rb:
            _rs = [math.hypot(q[1] - _cx, q[2] - _cy) for q in _rb]
            print(f"HALKA HIZI {_rbv:.2f} m/s: r=[{min(_rs):.2f}..{max(_rs):.2f}] m "
                  f"(ada 5.3, dış 10.7) süre={_rb[-1][0] - _rb[0][0]:.1f} s")
    traj, events, n = run_sim()
    print(f"=== HIZLI 2D KAVŞAK SİMÜLASYONU (ALIGN_SOL={mpn.TURN_EXIT_ALIGN_DEG}°, ALIGN_SAĞ={mpn.TURN_EXIT_ALIGN_DEG_RIGHT}°, OUT_SWING={mpn.TURN_ARC_MAX_OUT_SWING_M}m) ===")
    for ev in events:
        print(" ", ev)

    cx, cy = ll_to_enu(*n._rb_center_ll)
    seg3 = [q for q in traj if -35.0 <= q[1] <= -20.0 and q[2] < -15.0]
    rb   = [q for q in traj if q[1] > -19.5 and q[2] < -10.5 and q[4] <= 21]
    seg4 = [q for q in traj if -8.0 <= q[1] <= 15.0 and 0.0 <= q[2] <= 8.0]
    seg5 = [q for q in traj if q[1] >= 15.0 and -18.0 <= q[2] <= 4.5]

    print("\n=== KAVŞAK RAPORU (Şerit içi hedef: taşma <= 0.80 m) ===")
    if seg3:
        ys = [q[2] for q in seg3]
        print(f"  #3 Sol -> Halka girişi (ref y=-19.91): y=[{min(ys):+.2f}..{max(ys):+.2f}] | sola taşma={max(ys)-(-19.91):+.2f}m, sağa={-19.91-min(ys):+.2f}m")
    if rb:
        rs = [math.hypot(q[1]-cx, q[2]-cy) for q in rb]
        print(f"  Döner kavşak (ada=5.3m, dış=10.7m)   : r=[{min(rs):.2f}..{max(rs):.2f}]m")
    if seg4:
        ys = [q[2] for q in seg4]
        print(f"  #4 Sağ -> Tünel        (ref y=+3.58) : y=[{min(ys):+.2f}..{max(ys):+.2f}] | sola taşma={max(ys)-3.58:+.2f}m, sağa={3.58-min(ys):+.2f}m")
    if seg5:
        xs = [q[1] for q in seg5]
        print(f"  #5 Sağ -> Güney yol    (ref x=+19.57): x=[{min(xs):+.2f}..{max(xs):+.2f}] | ters şerit taşma={max(xs)-19.57:+.2f}m")
