#!/usr/bin/env python3
"""Durak cebi manevrası.

Durak (STOP) noktasına varınca araç sağa yanaşır (S manevrası), kısa süre bekler,
şeride döner. Manevra steer/hızı normal referansı ezer (vehicle_controller MANEUVER).
Burada iki parça test edilir:
  1) mission_planning _durak_step yön-tabanlı durum makinesi (faz geçişleri, done)
  2) mission_manager: STOP artık düz geçilmiyor; durak_active bayrağı, tamamlanınca advance
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mission_planning_node import (  # noqa: E402
    MissionPlanningNode,
    DURAK_TURN_DEG,
    DURAK_EXIT_TURN_DEG,
    DURAK_ALIGN_TOL_DEG,
    DURAK_STEER,
    DURAK_CRAWL_RATIO,
)

class _Log:
    def warn(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass


def _run_checks():
    ok = fail = 0

    def check(n, c):
        nonlocal ok, fail
        print(f"  {'PASS' if c else 'FAIL'} {n}")
        ok += c
        fail += (not c)

    # ── 1) _durak_step durum makinesi ──
    print("── 1) _durak_step S manevrası ──")
    n = object.__new__(MissionPlanningNode)
    n._durak_phase = "idle"
    n._durak_entry_heading = 0.0
    n._durak_hold_until = 0.0
    n._heading_deg = 100.0
    n.get_logger = lambda: _Log()

    s, v, d = n._durak_step()
    check("giris: steer +SAĞ, hız sürünme", s == DURAK_STEER and v == DURAK_CRAWL_RATIO and not d)
    check("giriş yönü yakalandı (100°)", abs(n._durak_entry_heading - 100.0) < 1e-9)

    n._heading_deg = 100.0 + DURAK_TURN_DEG * 0.5
    s, _, _ = n._durak_step()
    check("yarı yolda hâlâ giris (+SAĞ)", n._durak_phase == "giris" and s > 0)

    n._heading_deg = 100.0 + DURAK_TURN_DEG + 1
    s, _, _ = n._durak_step()
    check("yeterince döndü -> duzel_in (-SOL)", n._durak_phase == "duzel_in" and s < 0)

    n._heading_deg = 100.0 + DURAK_ALIGN_TOL_DEG - 1
    s, v, _ = n._durak_step()
    check("düzeldi -> bekle (hız 0, steer 0)", n._durak_phase == "bekle" and v == 0.0 and s == 0.0)
    check("bekleme sayacı kuruldu", n._durak_hold_until > 0)

    n._durak_hold_until = time.monotonic() + 10
    _, v, _ = n._durak_step()
    check("bekleme dolmadan duruyor", n._durak_phase == "bekle" and v == 0.0)

    n._durak_hold_until = time.monotonic() - 1
    s, _, d = n._durak_step()
    check("bekleme doldu -> cikis (-SOL)", n._durak_phase == "cikis" and s < 0 and not d)

    # çıkışta sola DURAK_EXIT_TURN_DEG dönünce manevra biter (sağa savuran duzel_out YOK)
    n._heading_deg = 100.0 - DURAK_EXIT_TURN_DEG - 1
    _, _, d = n._durak_step()
    check("burun şeride kırıldı -> tamam (done, idle)", d and n._durak_phase == "idle")

    print("\n── 2) 360° sarma (entry 355°) ──")
    n._durak_phase = "idle"
    n._heading_deg = 355.0
    n._durak_step()  # entry=355, faz=giris
    n._heading_deg = (355.0 + DURAK_TURN_DEG + 2) % 360.0
    n._durak_step()
    check("355°+32° sarması giris->duzel_in", n._durak_phase == "duzel_in")

    # ── 3) mission_manager durak akışı ──
    print("\n── 3) mission_manager STOP -> durak manevrası ──")
    from mission_manager import MissionManager  # noqa: E402
    from waypoint_manager import GpsPosition, MissionPlan, MissionPoint, TaskType  # noqa: E402

    durak = MissionPoint(index=0, point_id=0, name="durak_1", lat=40.7901161, lon=29.5089082,
                         task=TaskType.STOP, heading_deg=None, speed_limit_ratio=1.0, arrival_radius_m=3.0)
    nextp = MissionPoint(index=1, point_id=1, name="cp", lat=40.7902000, lon=29.5089082,
                         task=TaskType.CHECKPOINT, heading_deg=None, speed_limit_ratio=1.0, arrival_radius_m=3.0)
    mgr = MissionManager(MissionPlan(points=[durak, nextp]))

    # Durak noktasının tam üstünde: arrived olmalı
    pos = GpsPosition(lat=durak.lat, lon=durak.lon, heading_deg=0.0)
    state, dec = mgr.update(pos, now_s=0.0)
    check("durakta durak_active=True", dec.durak_active is True)
    check("waypoint ilerlemedi (hâlâ durak)", state.current_task == TaskType.STOP)

    # Bir tık daha: hâlâ tutuyor (manevra sürüyor)
    state, dec = mgr.update(pos, now_s=1.0)
    check("manevra sürerken hâlâ durak_active", dec.durak_active is True)

    # Manevra bitti sinyali -> bir sonraki update advance etmeli
    mgr.notify_durak_completed()
    state, dec = mgr.update(pos, now_s=2.0)
    check("tamamlanınca durak_active temizlendi", dec.durak_active is False)
    check("waypoint ilerledi (checkpoint)", state.current_task == TaskType.CHECKPOINT)

    # ── 4) Durak çıkışı: geride kalmış (>6m, arkada) ara waypoint'leri atlama ──
    print("\n── 4) durak çıkışı sonrası geride kalan ara wp atlama ──")
    LAT0, LON0 = 40.7899, 29.5089
    M_PER_DEG_LAT = 111048.5

    def mp(idx, y_m, task, name):
        return MissionPoint(
            index=idx, point_id=idx, name=name,
            lat=LAT0 + y_m / M_PER_DEG_LAT, lon=LON0,
            task=task, heading_deg=None, speed_limit_ratio=1.0, arrival_radius_m=3.0,
        )

    plan_d2 = MissionPlan(points=[
        mp(0, 12.5, TaskType.STOP, "durak_2"),
        mp(1, 7.0, TaskType.CHECKPOINT, "route_mid"),
        mp(2, 3.6, TaskType.CHECKPOINT, "route_junc47"),
        mp(3, -16.6, TaskType.CHECKPOINT, "route_ahead48"),
    ])
    mgr2 = MissionManager(plan_d2)
    mgr2.update(GpsPosition(lat=LAT0 + 12.5 / M_PER_DEG_LAT, lon=LON0, heading_deg=180.0), now_s=0.0)
    mgr2.notify_durak_completed()

    n_skip = object.__new__(MissionPlanningNode)
    n_skip._manager = mgr2
    n_skip._min_dist_wp_idx = 0
    n_skip._min_dist_to_wp = 0.5
    n_skip.get_logger = lambda: _Log()

    pos_exit = GpsPosition(lat=LAT0 + 0.4 / M_PER_DEG_LAT, lon=LON0, heading_deg=180.0)
    ws_after, _ = n_skip._skip_passed_waypoints_after_durak(pos_exit)
    check("geride kalan route_mid ve route_junc47 atlandı -> hedef route_ahead48",
          ws_after.current_wp is not None and ws_after.current_wp.name == "route_ahead48")
    check("yeni hedefin bearing hatası önde (|b_err| < 20°)", abs(ws_after.bearing_error_deg) < 20.0)
    check("offroute min_dist sıfırlandı", n_skip._min_dist_wp_idx == -1)

    # Görev noktası (PARK_ENTRY) geride bile kalsa ASLA atlanmamalı
    plan_prot = MissionPlan(points=[
        mp(0, 12.5, TaskType.STOP, "durak_x"),
        mp(1, 5.0, TaskType.PARK_ENTRY, "park_giris"),
        mp(2, -10.0, TaskType.PARK, "park"),
    ])
    mgr3 = MissionManager(plan_prot)
    mgr3.update(GpsPosition(lat=LAT0 + 12.5 / M_PER_DEG_LAT, lon=LON0, heading_deg=180.0), now_s=0.0)
    mgr3.notify_durak_completed()
    n_skip._manager = mgr3
    ws_prot, _ = n_skip._skip_passed_waypoints_after_durak(pos_exit)
    check("korunan görev noktası (park_giris) atlanmadı",
          ws_prot.current_wp is not None and ws_prot.current_wp.name == "park_giris")
    return ok, fail


def test_durak_maneuver():
    ok, fail = _run_checks()
    assert fail == 0 and ok > 0


if __name__ == "__main__":
    ok, fail = _run_checks()
    print(f"\n{'='*40}\nSONUÇ: {ok} PASS, {fail} FAIL\n{'='*40}")
    sys.exit(1 if fail else 0)
