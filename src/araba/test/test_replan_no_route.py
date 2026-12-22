#!/usr/bin/env python3
"""Sahte REPLAN: no_route ve gereksiz TURN bırakma düzeltmesi testleri.

Gerçek teknofest_centerlines.geojson + teknofest_gorev.geojson üzerinde tam_tur_11'de
gözlenen tüm senaryoları doğrular:
  1) Tek çıkışlı düğümde _turn_blocked_edges boş küme döner (asla no_route üretmez)
  2) Virajda (node 44, heading=249°) gelen kenar (43->44, 180°) referans alınır:
     yalnız (44, 41) sola çıkış bloke edilir, düz çıkış (44, 45) açık kalır
  3) Emniyet ağı: straight_ok=True iken hiçbir kavşağın tüm çıkışları bloke edilmez
  4) _remaining_plan_uses_any_edge: node 44'te (44, 41) planda yok -> gereksiz replan
     ve TURN bırakma yok; node 47'de (47, 38) planda var -> replan tetiklenir
  5) Durak ön-penceresi (durak_active=True, durak_phase='idle'): replan ertelenir ve
     durak_2 atlanmaz; manevra başlayınca (durak_phase='giris') replan tek kez çalışır
  6) Durak çıkışında araç karşı şeride (node 38) yaklaşınca bağlı kavşak (47) kilidi
     korunur -> sahte node-38 no_route oluşmaz
"""
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import _paths  # noqa: E402,F401

MISSIONS_DIR = Path(__file__).resolve().parents[1] / "missions"

from deos_algorithms.geojson_mission_reader import GeoJsonMissionReader  # noqa: E402
from deos_algorithms.mission_manager import MissionManager  # noqa: E402
from deos_algorithms.route_graph import (  # noqa: E402
    build_graph_from_centerlines_geojson,
    load_centerlines_geojson,
    nearest_node_id,
)
from deos_algorithms.route_planner import route_mission_plan_via_graph  # noqa: E402
from mission_planning_node import MissionPlanningNode  # noqa: E402

LAT0, LON0 = 40.7899, 29.5089
M_PER_DEG_LAT = 111320.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))


def xy2ll(x: float, y: float) -> tuple[float, float]:
    return LAT0 + y / M_PER_DEG_LAT, LON0 + x / M_PER_DEG_LON


class PubStub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class LogStub:
    def __init__(self):
        self.infos = []
        self.warns = []
        self.errors = []

    def info(self, msg, *a, **k):
        self.infos.append(str(msg))

    def warn(self, msg, *a, **k):
        self.warns.append(str(msg))

    def error(self, msg, *a, **k):
        self.errors.append(str(msg))


def make_real_node():
    base_plan = GeoJsonMissionReader().read_file(str(MISSIONS_DIR / "teknofest_gorev.geojson"))
    lines = load_centerlines_geojson(str(MISSIONS_DIR / "teknofest_centerlines.geojson"))
    graph = build_graph_from_centerlines_geojson(lines)
    init_plan = route_mission_plan_via_graph(base_plan, graph, tunnel_mandatory=True)

    n = object.__new__(MissionPlanningNode)
    n._log = LogStub()
    n.get_logger = lambda: n._log
    n._route_graph = graph
    n._base_plan = base_plan
    n._plan_points = list(init_plan.points)
    n._manager = MissionManager(init_plan)
    n._tunnel_mandatory = True
    n._tunnel_segs = []
    n._in_tunnel_zone = False
    n._mission_idx = 0
    n._require_go = False
    n._go_ok = True
    n._heading_deg = 249.0
    n._datum_lat_deg = LAT0
    n._datum_lon_deg = LON0
    n._m_per_deg_lat = M_PER_DEG_LAT
    n._m_per_deg_lon = M_PER_DEG_LON
    n._gps_stamp = time.monotonic()
    n._final_odom_stamp = time.monotonic()
    n._odom_lat = None
    n._odom_lon = None
    n._last_turn_dist_m = 999.0
    n._last_ctrl_xy = None
    n._last_steering = 0.0
    n._last_speed = 0.0
    n._last_task = ""
    n._last_arrived = False
    n._last_park_mode = False
    n._last_park_remaining = 0.0
    n._turn_perm = {"left": False, "straight": True, "right": True, "forced_direction": None}
    n._replanned_restr_sig = None
    n._replanned_restr_node = None
    n._restr_junction = None
    n._restr_junction_min_d = float("inf")
    n._turn_perm_ignore_until = 0.0
    n._turn_perm_origin = None
    n._turn_perm_origin_sig = None
    n._road_blocked = False
    n._entry_blocked = False
    n._blocked_edges = set()
    n._last_turn_replan_sig = ""
    n._last_turn_replan_t = 0.0
    n._route_unstable_until = 0.0
    n._no_route_until = 0.0
    n._min_dist_wp_idx = -1
    n._min_dist_to_wp = float("inf")
    n._last_offroute_replan_t = 0.0
    n._turn_active = False
    n._turn_suppress_priority = False
    n._turn_is_roundabout = False
    n._turn_rb_exit_idx = None
    n._rb_keys = set()
    n._turn_wp_index = None
    n._turn_path = None
    n._turn_path_origin = None
    n._turn_arc_s_exit = 0.0
    n._turn_arc_s_here = 0.0
    n._turn_engage_dist = None
    n._turn_is_right = False
    n._curve_skip_logged_idx = -1
    n._maneuver_active = False
    n._durak_phase = "idle"
    n._durak_entry_heading = 0.0
    n._durak_hold_until = 0.0
    n._durak_engaged = False
    n._durak_min_wp_d = float("inf")
    n._pub_steer = PubStub()
    n._pub_speed = PubStub()
    n._pub_task = PubStub()
    n._pub_arrived = PubStub()
    n._pub_park_mode = PubStub()
    n._pub_park_remaining = PubStub()
    n._pub_turn_active = PubStub()
    n._pub_roundabout_active = PubStub()
    n._pub_intersection_passed = PubStub()
    n._pub_maneuver = PubStub()
    return n


ok = 0
fail = 0


def check(name: str, cond: bool) -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  PASS {name}")
    else:
        fail += 1
        print(f"  FAIL {name}")


# ── 1) Tek çıkışlı düğüm: bloklama yok ──
n = make_real_node()
check("tek çıkışlı düğüm (45) boş küme döner", n._turn_blocked_edges(cur_node=45, heading_deg=180.0) == set())
check("tek çıkışlı düğüm (46) boş küme döner", n._turn_blocked_edges(cur_node=46, heading_deg=240.0) == set())

# ── 2) Virajda (node 44, heading=249°) yalnız sola çıkış (44, 41) bloke edilir ──
b44 = n._turn_blocked_edges(cur_node=44, heading_deg=249.0)
check("node 44 (heading=249°, planlı) yalnız (44,41) bloke", b44 == {(44, 41)})
n._plan_points = []
b44_noplan = n._turn_blocked_edges(cur_node=44, heading_deg=249.0)
check("node 44 (heading=249°, plansız) graf gelen kenarıyla yalnız (44,41) bloke", b44_noplan == {(44, 41)})

# ── 3) Emniyet ağı: aşırı sapmış heading (315°) ile bile tüm çıkışlar kapanmaz ──
b44_extreme = n._turn_blocked_edges(cur_node=44, heading_deg=315.0)
check("node 44 (heading=315°) tüm çıkışlar bloke edilmez", len(b44_extreme) < 2)

# ── 4) _remaining_plan_uses_any_edge ──
n = make_real_node()
check("ilk planda (44, 41) kullanılmıyor", not n._remaining_plan_uses_any_edge(0, {(44, 41)}))
check("ilk planda (47, 38) kullanılıyor", n._remaining_plan_uses_any_edge(0, {(47, 38)}))

# ── 5) Gerçek _gps_cb: node 44 yaklaşımında sahte replan / no_route / TURN bırakma YOK ──
n = make_real_node()
# Manager'ı node 43 (index 10) civarına getir
n._mission_idx = 2  # durak_2 sıradaki
for _ in range(10):
    n._manager.wp.advance()
n._turn_active = True
n._turn_suppress_priority = True
n._turn_wp_index = 10
n._turn_path = [(0.0, 0.0), (0.0, -5.0)]
n._turn_path_origin = xy2ll(-36.35, 24.06)

for x, y, hdg in [(-33.2, 22.3, 245.0), (-34.5, 21.8, 249.0), (-35.4, 21.4, 245.0), (-36.1, 21.1, 239.0)]:
    n._heading_deg = hdg
    lat, lon = xy2ll(x, y)
    n._gps_cb(SimpleNamespace(latitude=lat, longitude=lon))

check("node 44 geçişinde 0 ERROR (no_route yok)", len(n._log.errors) == 0)
check("node 44 geçişinde gereksiz replan tetiklenmedi", not any("REPLAN:" in w for w in n._log.warns))
check("node 44 geçişinde rota_oturmadi oluşmadı", not n._route_unstable())
check(
    f"node 44 için kilit oluştu (_replanned_restr_node={n._replanned_restr_node}, junc={n._restr_junction})",
    n._replanned_restr_node == 44,
)

# ── 6) durak_2 ön-penceresinde replan ertelenir -> durak_2 atlanmaz; manevrada 1 kez replan -> node 38 no_route YOK ──
n2 = make_real_node()
n2._mission_idx = 2  # durak_2
# Manager'ı durak_2 (nid=45, index 12) üzerine getir
for _ in range(12):
    n2._manager.wp.advance()
n2._heading_deg = 164.0
# Araç durak_2 hizasında (-37.7, 11.4): durak_active=True, durak_phase='idle', node 47 7.9m ileride
lat, lon = xy2ll(-37.7, 11.4)
n2._gps_cb(SimpleNamespace(latitude=lat, longitude=lon))
check("durak_2 ön-penceresinde node 47'ye bağlandı",
      n2._restr_junction is not None and nearest_node_id(n2._route_graph, lat=n2._restr_junction[0], lon=n2._restr_junction[1]) == 47)
check("durak_2 ön-penceresinde replan ertelendi (durak atlanmadı)", not any("REPLAN: ok" in w for w in n2._log.warns))
check("durak_2 engaged korundu", n2._durak_engaged is True)

# Şimdi durak manevrası başlasın (y=9.2m -> _d_wp=3.4m > min_d(1.8m) + DURAK_PAST_M(1.5m))
lat, lon = xy2ll(-36.6, 9.2)
n2._heading_deg = 155.0
n2._gps_cb(SimpleNamespace(latitude=lat, longitude=lon))
check("durak_2 manevrası başladı (phase != idle)", n2._durak_phase != "idle")

# Bir sonraki tikte (phase='giris') replan arka planda 1 kez çalışıp (47, 38)'i bloklamalı
lat, lon = xy2ll(-36.4, 8.5)
n2._heading_deg = 160.0
n2._gps_cb(SimpleNamespace(latitude=lat, longitude=lon))
replan_ok_cnt = sum(1 for w in n2._log.warns if "REPLAN: ok" in w)
check("durak_2 manevrası sırasında node 47 replan'i 1 kez başarılı oldu", replan_ok_cnt == 1)
check("node 47 kilitlendi (_replanned_restr_node=47)", n2._replanned_restr_node == 47)
check("yeni planda (47, 38) artık yok (göbekten rota)", not n2._remaining_plan_uses_any_edge(0, {(47, 38)}))

# Durak çıkışı: araç (-34.7, -0.3) yön=133° (nearest_node_id karşı şerit node 38'e kayar)
lat, lon = xy2ll(-34.7, -0.3)
n2._heading_deg = 133.0
n2._gps_cb(SimpleNamespace(latitude=lat, longitude=lon))
check("durak çıkışı node 38 kaymasında 0 ERROR (no_route yok)", len(n2._log.errors) == 0)
check("durak çıkışında ikinci replan tetiklenmedi", sum(1 for w in n2._log.warns if "REPLAN: ok" in w) == 1)

print(f"\n{ok} PASS / {fail} FAIL")
sys.exit(1 if fail else 0)
