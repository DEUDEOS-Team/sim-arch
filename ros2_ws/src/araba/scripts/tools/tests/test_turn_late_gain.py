#!/usr/bin/env python3
"""Geç-tetikleme steer kazancı.

Kavşak dönüşü ~6 m kala başlıyor (köşe ancak önceki wp geçilince current olur);
tetikleme mesafesi küçükse steer güçlendirilir. Viraj ve halka muaf.
"""
import sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mission_planning_node as mpn
from mission_planning_node import MissionPlanningNode

def _run_checks():
    ok = fail = 0

    def check(n, c):
        nonlocal ok, fail
        print(f"  {'PASS' if c else 'FAIL'} {n}")
        ok += c
        fail += (not c)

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
    return ok, fail


def test_turn_late_gain():
    ok, fail = _run_checks()
    assert fail == 0 and ok > 0


if __name__ == "__main__":
    ok, fail = _run_checks()
    print(f"\n{'='*40}\nSONUÇ: {ok} PASS, {fail} FAIL\n{'='*40}")
    sys.exit(1 if fail else 0)
