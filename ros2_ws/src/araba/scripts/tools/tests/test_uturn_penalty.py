#!/usr/bin/env python3
"""U dönüşü cezası doğrulaması (sola-dönülmez, kenar 47->38 bloklu)."""
import math
import sys
from pathlib import Path

_ARABA_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ARABA_ROOT / "scripts"))

from deos_algorithms.route_graph import (
    build_graph_from_centerlines_geojson,
    load_centerlines_geojson,
    _bearing_deg,
    _angle_diff_deg,
)
from deos_algorithms.route_planner import route_remaining_mission_via_graph
from deos_algorithms.geojson_mission_reader import GeoJsonMissionReader
from deos_algorithms.geo_utils import haversine_m

DL, DO = 40.7899, 29.5089
R = 6371000.0


def enu(lat, lon):
    return (math.radians(lon - DO) * R * math.cos(math.radians(DL)),
            math.radians(lat - DL) * R)


def count_uturns(points):
    """Rota noktalarında etkin-yön mantığıyla ~180° ters dönüş say (kısa kenar yönü taşır)."""
    n = 0
    ref = None
    acc = 0.0
    for p0, p1 in zip(points, points[1:]):
        b = _bearing_deg(p0.lat, p0.lon, p1.lat, p1.lon)
        seg = haversine_m(p0.lat, p0.lon, p1.lat, p1.lon)
        if ref is None:
            ref, acc = b, 0.0
            continue
        dev = abs(_angle_diff_deg(b, ref))
        if dev >= 150.0:
            if acc < 8.0:
                n += 1
            ref, acc = b, 0.0
        elif dev <= 30.0:
            acc = 0.0
        elif acc + seg >= 8.0:
            ref, acc = b, 0.0
        else:
            acc += seg
    return n


def test_uturn_penalty():
    data = load_centerlines_geojson(str(_ARABA_ROOT / "missions" / "teknofest_centerlines.geojson"))
    g = build_graph_from_centerlines_geojson(data)
    mission = GeoJsonMissionReader().read_file(str(_ARABA_ROOT / "missions" / "test_gorev_kavsak.geojson"))

    sign_lat = DL + 9.5 / 111320.0
    sign_lon = DO + (-36.1) / (111320.0 * math.cos(math.radians(DL)))

    plan_open = route_remaining_mission_via_graph(
        mission, g, current_lat=sign_lat, current_lon=sign_lon, start_index=2,
        blocked_edges=set(), fallback_to_original_on_failure=False)
    plan_blocked = route_remaining_mission_via_graph(
        mission, g, current_lat=sign_lat, current_lon=sign_lon, start_index=2,
        blocked_edges={(47, 38)}, fallback_to_original_on_failure=False)

    assert len(plan_open.points) > 0
    assert len(plan_blocked.points) > len(plan_open.points)
    assert count_uturns(plan_open.points) == 0
    assert count_uturns(plan_blocked.points) == 0

    xy_open = [enu(p.lat, p.lon) for p in plan_open.points]
    xy_blocked = [enu(p.lat, p.lon) for p in plan_blocked.points]
    # Bloklanan kenar (47->38) kuzey kolundaki (-32.9, 3.6) noktasından geçer; alternatif rota oradan geçmez
    assert any(abs(x + 32.9) < 0.5 and abs(y - 3.6) < 0.5 for x, y in xy_open)
    assert not any(abs(x + 32.9) < 0.5 and abs(y - 3.6) < 0.5 for x, y in xy_blocked)
    # İki rota da aynı hedefe ulaşır
    assert abs(xy_open[-1][0] - xy_blocked[-1][0]) < 0.5
    assert abs(xy_open[-1][1] - xy_blocked[-1][1]) < 0.5


if __name__ == "__main__":
    test_uturn_penalty()
    data = load_centerlines_geojson(str(_ARABA_ROOT / "missions" / "teknofest_centerlines.geojson"))
    g = build_graph_from_centerlines_geojson(data)
    mission = GeoJsonMissionReader().read_file(str(_ARABA_ROOT / "missions" / "test_gorev_kavsak.geojson"))

    SIGN_LAT = DL + 9.5 / 111320.0
    SIGN_LON = DO + (-36.1) / (111320.0 * math.cos(math.radians(DL)))

    for name, blocked in (("KISITSIZ", set()), ("SOLA-DONULMEZ (47->38 bloklu)", {(47, 38)})):
        plan = route_remaining_mission_via_graph(
            mission, g, current_lat=SIGN_LAT, current_lon=SIGN_LON, start_index=2,
            blocked_edges=blocked, fallback_to_original_on_failure=False)
        xy = [enu(p.lat, p.lon) for p in plan.points]
        ut = count_uturns(plan.points)
        print(f"\n== {name}: wp={len(plan.points)} u_donusu={ut}")
        print("  " + " -> ".join(f"({x:.1f},{y:.1f})" for x, y in xy))
