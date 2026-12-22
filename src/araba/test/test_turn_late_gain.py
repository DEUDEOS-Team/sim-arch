#!/usr/bin/env python3
"""Geç-tetikleme steer kazancı.

Kavşak dönüşü ~6 m kala başlıyor (köşe ancak önceki wp geçilince current olur);
tetikleme mesafesi küçükse steer güçlendirilir. Viraj ve halka muaf.
"""
import sys, types
import _paths  # noqa: E402,F401
import mission_planning_node as mpn
from mission_planning_node import MissionPlanningNode

ok = fail = 0
def check(n, c):
    global ok, fail
    print(f"  {'PASS' if c else 'FAIL'} {n}"); ok += c; fail += (not c)

n = object.__new__(MissionPlanningNode)
n._turn_is_roundabout = False

print("── 1) Kazanç mesafeyle ölçekleniyor ──")
n._turn_engage_dist = 10.0; check("10 m -> 1.00x", abs(n._turn_late_gain() - 1.00) < 0.01)
n._turn_engage_dist = 6.0;  check("6 m -> 1.67x", abs(n._turn_late_gain() - 1.667) < 0.02)
n._turn_engage_dist = 4.0;  check("4 m -> tavan 1.80x", abs(n._turn_late_gain() - 1.80) < 0.01)
n._turn_engage_dist = 12.0; check("12 m (erken) -> 1.00x taban", abs(n._turn_late_gain() - 1.00) < 0.01)

print("\n── 2) Halka muaf ──")
n._turn_is_roundabout = True; n._turn_engage_dist = 6.0
check("halka -> 1.00x", abs(n._turn_late_gain() - 1.00) < 0.01)

print("\n── 3) engage_dist yoksa 1.00x (güvenli varsayılan) ──")
n._turn_is_roundabout = False; n._turn_engage_dist = None
check("None -> 1.00x", abs(n._turn_late_gain() - 1.00) < 0.01)

print("\n── 4) Yay çıkışında (T2) kazanç 1.00x'e sönümlenir ──")
n._turn_engage_dist = 6.0; n._turn_arc_s_exit = 18.0
n._turn_arc_s_here = 10.0; check("yay ortası (s=10) -> tam 1.67x", abs(n._turn_late_gain() - 1.667) < 0.02)
n._turn_arc_s_here = 16.75; check("T2'ye 1.25 m kala -> yarı ~1.33x", abs(n._turn_late_gain() - 1.333) < 0.02)
n._turn_arc_s_here = 18.0; check("T2 geçilince (s=18) -> 1.00x", abs(n._turn_late_gain() - 1.00) < 0.01)
n._turn_arc_s_here = 20.0; check("çıkış uzantısında (s=20) -> 1.00x", abs(n._turn_late_gain() - 1.00) < 0.01)

print("\n── 5) Bölünmüş düz çıkış (_straight_exit_len_m) park girişi R=4.0m'yi korur ──")
import math
from deos_algorithms.waypoint_manager import GpsPosition
LAT0, LON0 = 40.7899, 29.5089
M_LAT = 111320.0
M_LON = 111320.0 * math.cos(math.radians(LAT0))
def pt(x, y):
    return types.SimpleNamespace(lat=LAT0 + y / M_LAT, lon=LON0 + x / M_LON)

n2 = object.__new__(MissionPlanningNode)
n2._rb_keys = set()
n2._turn_is_roundabout = False
n2._turn_is_right = False
n2._turn_engage_dist = 4.1
# Park girişi: (19.57,-41.7) -> (11.08,-41.7) -> (11.08,-45.11) -> (11.08,-48.11) -> (11.08,-63.55)
n2._plan_points = [pt(19.57, -41.70), pt(11.08, -41.70), pt(11.08, -45.11), pt(11.08, -48.11), pt(11.08, -63.55)]
sl = n2._straight_exit_len_m(1, 180.0)
check(f"ardışık düz çıkış toplamı ~21.8 m (ölçülen {sl:.1f} m)", 21.0 <= sl <= 22.5)
n2._build_turn_arc(n2._plan_points[1], n2._plan_points[2], 270.0, -90.0, straight_exit_m=sl)
check(f"tam R=4.0 m yay korundu (s_exit={n2._turn_arc_s_exit:.1f} m > 17 m)", n2._turn_arc_s_exit > 17.0)

print("\n── 6) Geç-tetikleme kazancı ters yöne direksiyonu büyütmez ──")
# Sola dönüşte (_turn_is_right=False), yay öncesi araç hafif güneye bakıyorsa (256°)
# pre-arc sağa düzeltme ister: 1.8x uygulanmamalı.
n2._turn_path = [(0.0, 0.0), (-10.0, 0.0)]
n2._turn_path_origin = (n2._plan_points[1].lat, n2._plan_points[1].lon)
n2._turn_arc_s_exit = 10.0
n2._turn_arc_s_here = 0.0
pos_pre = GpsPosition(lat=n2._plan_points[1].lat, lon=n2._plan_points[1].lon, heading_deg=256.0)
st_opp = n2._turn_arc_steering(pos_pre)
n2._turn_engage_dist = 10.0  # 1.0x referans
st_ref = n2._turn_arc_steering(pos_pre)
check(f"ters yönlü sağ düzeltme 1.8x büyütülmedi ({st_opp:+.3f} == {st_ref:+.3f})", st_opp is not None and abs(st_opp - st_ref) < 1e-6)
# Dönüş yönündeki (sola) direksiyonda 1.8x hâlâ çalışır
pos_left = GpsPosition(lat=n2._plan_points[1].lat, lon=n2._plan_points[1].lon, heading_deg=284.0)
n2._turn_engage_dist = 4.1
st_same_18 = n2._turn_arc_steering(pos_left)
n2._turn_engage_dist = 10.0
st_same_10 = n2._turn_arc_steering(pos_left)
check(f"dönüş yönündeki sola direksiyon 1.8x güçlendirildi ({st_same_18:+.3f} < {st_same_10:+.3f})", st_same_18 < st_same_10 - 0.1)

print(f"\n{'='*40}\nSONUÇ: {ok} PASS, {fail} FAIL\n{'='*40}")
sys.exit(1 if fail else 0)
