#!/usr/bin/env python3
"""Tünel hız tavanı bölgesi (mission_planning_node.in_tunnel_speed_zone).

Gerçek teknofest_centerlines.geojson tünel kenarlarıyla:
  1) tünel içi (iki şerit, iki yön) -> bölgede
  2) dik kavşak dönüşüyle girişe yaklaşırken (girişe doğru) -> bölgede
  3) girişe yakın ama başka yöne giderken -> bölgede DEĞİL
  4) çıkıştan sonra TUNNEL_EXIT_M içinde -> bölgede, daha ötesi -> değil
  5) tünelden uzak bir nokta -> değil
"""
import math
import sys
from pathlib import Path

import _paths  # noqa: E402,F401

from types import SimpleNamespace
from mission_planning_node import (  # noqa: E402
    MissionPlanningNode,
    TUNNEL_APPROACH_M,
    TUNNEL_EXIT_M,
    TURN_ARC_RADIUS_M,
    TURN_ARC_TUNNEL_EXIT_RADIUS_M,
    in_tunnel_speed_zone,
    tunnel_segments_xy,
)
from deos_algorithms.route_graph import (  # noqa: E402
    build_graph_from_centerlines_geojson,
    load_centerlines_geojson,
)

ok = fail = 0


def check(n, c):
    global ok, fail
    print(f"  {'PASS' if c else 'FAIL'} {n}")
    ok += c
    fail += (not c)


DATUM_LAT, DATUM_LON = 40.7899, 29.5089
_dlat = math.radians(DATUM_LAT)
_A, _E2 = 6378137.0, 6.69437999014e-3
_s2 = math.sin(_dlat) ** 2
M_LAT = math.radians(1.0) * _A * (1.0 - _E2) / (1.0 - _E2 * _s2) ** 1.5
M_LON = math.radians(1.0) * _A / math.sqrt(1.0 - _E2 * _s2) * math.cos(_dlat)


def to_xy(lat, lon):
    return ((lon - DATUM_LON) * M_LON, (lat - DATUM_LAT) * M_LAT)


cl = Path(__file__).resolve().parents[1] / "missions" / "teknofest_centerlines.geojson"
graph = build_graph_from_centerlines_geojson(load_centerlines_geojson(str(cl)), coord_round_decimals=7)
segs = tunnel_segments_xy(graph, to_xy)

print("tünel segmentleri:", [tuple(round(v, 1) for v in s) for s in segs])
check("haritada 2 yönlü tünel kenarı bulundu", len(segs) == 2)

east = next(s for s in segs if s[2] > s[0])   # doğuya giden şerit (x artıyor)
west = next(s for s in segs if s[2] < s[0])
ex0, ey, ex1, _ = east
wx0, wy, wx1, _ = west

z = lambda x, y, h: in_tunnel_speed_zone(x, y, h, segs)  # noqa: E731

# 1) tünel içi
check("doğu şeridi ortası, doğuya", z((ex0 + ex1) / 2, ey, 90.0))
check("doğu şeridinde 1.2 m sağa kaymış", z((ex0 + ex1) / 2, ey - 1.2, 100.0))
check("batı şeridi ortası, batıya", z((wx0 + wx1) / 2, wy, 270.0))

# 2) tam_tur_4'teki gibi güneyden kuzeye gelip sağa dönerek girişe yaklaşma
check("girişin 3.4 m güneyi, kuzeye gidiyor", z(ex0 - 0.3, ey - 3.4, 0.0))
check("girişin 5.5 m güneyi, kuzeye gidiyor", z(ex0 - 0.3, ey - 5.5, 2.0))
check("giriş x'inin biraz doğusundan yaklaşma", z(ex0 + 0.3, ey - 3.4, 355.0))

# 3) girişe yakın ama uzaklaşıyor / yanından geçiyor
check("girişin güneyi, güneye gidiyor -> değil", not z(ex0 - 0.3, ey - 3.4, 180.0))
check(f"girişten {TUNNEL_APPROACH_M + 2:.0f} m uzakta -> değil", not z(ex0, ey - (TUNNEL_APPROACH_M + 2.0), 0.0))

# 4) çıkış sonrası
check("çıkıştan 2 m sonra -> bölgede", z(ex1 + 2.0, ey, 90.0))
check(f"çıkıştan {TUNNEL_EXIT_M + 2:.0f} m sonra -> değil", not z(ex1 + TUNNEL_EXIT_M + 2.0, ey, 90.0))

# 5) uzak nokta (park alanı civarı, tam_tur_4 sonu)
check("park alanı (25.9,-91.5) -> değil", not z(25.9, -91.5, 159.0))

# 6) tünel çıkışı kavşak yarıçapı (#5 çıkış -> dar yay R=3.0m, #4 giriş -> normal R=4.0m)
by_id = {n.id: n for n in graph.nodes}
mp = object.__new__(MissionPlanningNode)
mp._route_graph = graph

n56 = by_id[56]  # #4 tünel girişi
n29 = by_id[29]  # #5 tünel çıkışı (doğu)
n30 = by_id[30]  # #5 sonrası güney
n28 = by_id[28]  # batı yönü tünel girişi
n57 = by_id[57]  # batı yönü tünel çıkışı

check("#5 doğu tünel çıkışı (56->29) tünel çıkışı sayılır", mp._is_tunnel_exit_corner(n29, n56, 90.0))
check("batı tünel çıkışı (28->57) tünel çıkışı sayılır", mp._is_tunnel_exit_corner(n57, n28, 270.0))
check("#4 doğu tünel GİRİŞİ (..->56) tünel çıkışı DEĞİLDİR", not mp._is_tunnel_exit_corner(n56, None, 0.0))
check("normal güney kavşağı (29->30) tünel çıkışı DEĞİLDİR", not mp._is_tunnel_exit_corner(n30, n29, 180.0))

mp._build_turn_arc(n29, n30, 90.0, 90.0, radius_m=TURN_ARC_RADIUS_M)
s_exit_norm = mp._turn_arc_s_exit
mp._build_turn_arc(n29, n30, 90.0, 90.0, radius_m=TURN_ARC_TUNNEL_EXIT_RADIUS_M)
s_exit_tun = mp._turn_arc_s_exit
check(
    f"tünel çıkışı yayı daha kısa/geç başlar (R={TURN_ARC_TUNNEL_EXIT_RADIUS_M}m < {TURN_ARC_RADIUS_M}m)",
    s_exit_tun < s_exit_norm - 1.0,
)

print(f"\n{ok} PASS, {fail} FAIL")
sys.exit(1 if fail else 0)
