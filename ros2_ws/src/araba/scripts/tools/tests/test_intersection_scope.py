#!/usr/bin/env python3
"""Yapışkan dönüş kısıtı düzeltmesi testleri:
1) traffic_sign_logic: sola-dönülmez kısıtı yapışkan; notify_intersection_passed temizler
2) mission_planning: _track_restriction_junction kavşağa bağlar, geçince yayınlar
3) _turn_perm_cb: geçiş sonrası bekleme penceresinde bayat kısıtı yok sayar
"""
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from traffic_sign_logic import TrafficSignLogic, SignDetection, SignClass, CONFIRM_FRAMES
from mission_planning_node import MissionPlanningNode, TURN_RULE_APPLY_DISTANCE_M
from std_msgs.msg import String


class PubStub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


class LogStub:
    def info(self, *a, **k): pass
    def warn(self, *a, **k): pass
    def error(self, *a, **k): pass


def _run_checks():
    ok = fail = 0

    def check(name, cond):
        nonlocal ok, fail
        if cond:
            ok += 1
            print(f"  PASS {name}")
        else:
            fail += 1
            print(f"  FAIL {name}")

    # ── 1) traffic_sign_logic ──
    logic = TrafficSignLogic()
    t = 100.0
    for i in range(CONFIRM_FRAMES + 1):
        st = logic.update([SignDetection(class_name=SignClass.NO_LEFT_TURN, confidence=0.9,
                                         bbox_px=(0, 0, 40, 40), estimated_distance_m=6.0)], now=t + i * 0.1)
    check("sola-dönülmez onaylandı -> left=False", st.turn_permissions.left is False)
    # Tabela görüşten çıktı, kısıt yapışkan kalmalı (SIGN_VALIDITY sonrası bile)
    st = logic.update([], now=t + 30.0)
    check("tabela kaybolunca kısıt hâlâ aktif (yapışkan)", st.turn_permissions.left is False)
    # Kavşak geçildi bildirimi kısıtı temizler
    logic.notify_intersection_passed()
    st = logic.update([], now=t + 31.0)
    check("notify_intersection_passed -> kısıt temiz", st.turn_permissions.left is True)

    # ── 2-3) mission_planning tarafı (Node başlatmadan, örnek üstünde) ──
    n = object.__new__(MissionPlanningNode)
    n._turn_perm = {"left": False, "straight": True, "right": True, "forced_direction": None}
    n._restr_junction = None
    n._restr_junction_min_d = float("inf")
    n._turn_perm_ignore_until = 0.0
    n._route_graph = None  # _is_junction -> True (graph yoksa ayrım yok)
    n._pub_intersection_passed = PubStub()
    n.get_logger = lambda: LogStub()

    J_LAT, J_LON = 40.78993, 29.50847  # sahte kavşak

    def wpstate(dist):
        return types.SimpleNamespace(
            current_wp=types.SimpleNamespace(lat=J_LAT, lon=J_LON),
            distance_to_wp_m=dist)

    def pos_at(d_north_m):
        return types.SimpleNamespace(lat=J_LAT + d_north_m / 111320.0, lon=J_LON)

    check("kısıt restrictive algılanıyor", MissionPlanningNode._perm_is_restrictive(n._turn_perm))
    check("pass_right restrictive DEĞİL",
          not MissionPlanningNode._perm_is_restrictive({"left": True, "straight": True, "right": True,
                                                        "forced_direction": "pass_right"}))

    # uzaktayken bağlanmaz
    n._track_restriction_junction(pos_at(-20.0), wpstate(20.0))
    check("uzakta (20m) bağlanmadı", n._restr_junction is None)
    # 8 m içinde bağlanır
    n._track_restriction_junction(pos_at(-7.0), wpstate(7.0))
    check("7 m'de kavşağa bağlandı", n._restr_junction is not None)
    # yaklaşırken yayın yok
    n._track_restriction_junction(pos_at(-2.0), wpstate(2.0))
    check("yaklaşırken yayın yok", len(n._pub_intersection_passed.msgs) == 0)
    # 3 m uzaklaştı (min 2 + histerezis 4 = 6 gerekli) — henüz değil
    n._track_restriction_junction(pos_at(3.0), wpstate(15.0))
    check("3 m geçince henüz yayın yok", len(n._pub_intersection_passed.msgs) == 0)
    # 6.5 m geçti -> intersection_passed
    n._track_restriction_junction(pos_at(6.5), wpstate(18.0))
    check("6.5 m geçince intersection_passed yayınlandı", len(n._pub_intersection_passed.msgs) == 1)
    check("yerel kısıt temizlendi", n._turn_perm is None)
    check("izleme sıfırlandı", n._restr_junction is None)

    # bekleme penceresi: bayat kısıtlı mesaj yok sayılır
    stale = String()
    stale.data = '{"left": false, "straight": true, "right": true, "forced_direction": null}'
    n._turn_perm_cb(stale)
    check("grace içinde bayat kısıt yok sayıldı", n._turn_perm is None)
    # pencere bitince kısıt yeniden kabul edilir (yeni tabela senaryosu)
    n._turn_perm_ignore_until = time.monotonic() - 0.1
    n._turn_perm_cb(stale)
    check("grace sonrası yeni kısıt kabul", n._turn_perm is not None and n._turn_perm["left"] is False)
    # izin verici mesaj grace içinde bile geçer
    n._turn_perm_ignore_until = time.monotonic() + 5.0
    allow = String()
    allow.data = '{"left": true, "straight": true, "right": true, "forced_direction": null}'
    n._turn_perm_cb(allow)
    check("grace içinde izin verici mesaj kabul", n._turn_perm is not None and n._turn_perm["left"] is True)

    # ── 4) Durak (STOP, kavşak değil) üzerindeyken yakındaki kavşağa bağlanma ──
    from mission_planning_node import TURN_PERM_MAX_TRAVEL_M

    n2 = object.__new__(MissionPlanningNode)
    n2._turn_perm = {"left": False, "straight": True, "right": True, "forced_direction": None}
    n2._restr_junction = None
    n2._restr_junction_min_d = float("inf")
    n2._turn_perm_ignore_until = 0.0
    n2._turn_perm_origin = None
    n2._turn_perm_origin_sig = None
    n2._replanned_restr_sig = None
    n2._replanned_restr_node = None
    n2._route_graph = None
    n2._pub_intersection_passed = PubStub()
    n2.get_logger = lambda: LogStub()

    STOP_PT = types.SimpleNamespace(lat=J_LAT + 9.0 / 111320.0, lon=J_LON, task="stop", name="durak_2")
    MID_PT = types.SimpleNamespace(lat=J_LAT + 3.5 / 111320.0, lon=J_LON, task="checkpoint", name="mid")
    JUNC_PT = types.SimpleNamespace(lat=J_LAT, lon=J_LON, task="checkpoint", name="junc_47")
    n2._plan_points = [STOP_PT, MID_PT, JUNC_PT]
    n2._is_junction = lambda wp: wp.name == "junc_47"

    # Araç durak_2'de (y=+7m), current_wp hâlâ STOP (kavşak değil), ama junc_47 7m mesafede!
    ws_durak = types.SimpleNamespace(current_wp=STOP_PT, distance_to_wp_m=2.0, wp_index=0)
    n2._track_restriction_junction(pos_at(7.0), ws_durak)
    check("durak_2 üzerindeyken yakındaki junc_47 kavşağına bağlandı",
          n2._restr_junction is not None and abs(n2._restr_junction[0] - J_LAT) < 1e-9)

    # Araç junc_47'yi geçip y=-4.5m'ye indi (min_d=0 + 4m) -> kısıt temizlenmeli
    n2._track_restriction_junction(pos_at(0.0), ws_durak)
    n2._track_restriction_junction(pos_at(-4.5), ws_durak)
    check("durak sonrası junc_47 geçilince kısıt temizlendi",
          n2._turn_perm is None and len(n2._pub_intersection_passed.msgs) == 1)

    # ── 5) Mesafe aşımı koruması (kavşağa bağlanamayan bayat kısıt) ──
    n3 = object.__new__(MissionPlanningNode)
    n3._turn_perm = {"left": False, "straight": True, "right": True, "forced_direction": None}
    n3._restr_junction = None
    n3._restr_junction_min_d = float("inf")
    n3._turn_perm_ignore_until = 0.0
    n3._turn_perm_origin = None
    n3._turn_perm_origin_sig = None
    n3._replanned_restr_sig = None
    n3._replanned_restr_node = None
    n3._plan_points = []
    n3._route_graph = None
    n3._is_junction = lambda wp: False
    n3._pub_intersection_passed = PubStub()
    n3.get_logger = lambda: LogStub()

    ws_far = types.SimpleNamespace(current_wp=STOP_PT, distance_to_wp_m=15.0, wp_index=0)
    n3._track_restriction_junction(pos_at(0.0), ws_far)
    check("mesafe aşımı öncesi kısıt aktif", n3._turn_perm is not None)
    n3._track_restriction_junction(pos_at(TURN_PERM_MAX_TRAVEL_M + 1.0), ws_far)
    check("TURN_PERM_MAX_TRAVEL_M aşılınca bayat kısıt temizlendi",
          n3._turn_perm is None and len(n3._pub_intersection_passed.msgs) == 1)

    # ── 6) _apply_turn_permissions: başka kavşağı ve replan edilmiş TURN yayını ezmez ──
    n4 = object.__new__(MissionPlanningNode)
    n4._turn_perm = {"left": False, "straight": True, "right": True, "forced_direction": None}
    n4._restr_junction = (J_LAT, J_LON)
    n4._turn_active = True
    n4._turn_is_roundabout = False
    n4._replanned_restr_sig = (("left",), None)
    OTHER_JUNC = types.SimpleNamespace(lat=J_LAT - 23.6 / 111320.0, lon=J_LON)

    st_other, mul_other = n4._apply_turn_permissions(-0.89, 5.0, current_wp=OTHER_JUNC)
    check("başka kavşakta (23.6m uzakta) eski kısıt sola dönüşü sıfırlamıyor",
          abs(st_other - (-0.89)) < 1e-6 and mul_other == 1.0)

    st_replan, mul_replan = n4._apply_turn_permissions(-0.89, 5.0, current_wp=JUNC_PT)
    check("replan edilmiş aktif TURN yayında kısıt direksiyonu sıfırlamıyor",
          abs(st_replan - (-0.89)) < 1e-6 and mul_replan == 1.0)

    n4._replanned_restr_sig = None
    n4._turn_active = False
    st_block, mul_block = n4._apply_turn_permissions(-0.89, 5.0, current_wp=JUNC_PT)
    check("aynı kavşakta replan yoksa kısıt sola dönüşü hâlâ engelliyor",
          st_block == 0.0 and mul_block == 0.6)
    return ok, fail


def test_intersection_scope():
    ok, fail = _run_checks()
    assert fail == 0 and ok > 0


if __name__ == "__main__":
    ok, fail = _run_checks()
    print(f"\n{ok} PASS / {fail} FAIL")
    sys.exit(1 if fail else 0)
