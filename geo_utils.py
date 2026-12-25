"""
geo_utils.py
------------
GPS/coğrafi yardımcı fonksiyonlar — tek kaynak, tüm modüllerde paylaşılır.
"""

from __future__ import annotations

import functools
import math

EARTH_RADIUS_M = 6_371_000.0
WGS84_A_M = 6_378_137.0
WGS84_E2 = 6.69437999014e-3
BASE_TO_CENTER_Y = -0.675


@functools.lru_cache(maxsize=256)
def wgs84_meters_per_deg(datum_lat_deg: float) -> tuple[float, float]:
    """WGS84 elipsoidinde ``datum_lat_deg`` için ``(m_per_deg_lat, m_per_deg_lon)``."""
    lat0 = math.radians(float(datum_lat_deg))
    s2 = math.sin(lat0) ** 2
    n_rad = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * s2)
    m_rad = WGS84_A_M * (1.0 - WGS84_E2) / (1.0 - WGS84_E2 * s2) ** 1.5
    return math.radians(1.0) * m_rad, math.radians(1.0) * n_rad * math.cos(lat0)


def ll_to_enu_m(
    lat: float, lon: float, datum_lat_deg: float, datum_lon_deg: float
) -> tuple[float, float]:
    """WGS84 ``(lat, lon)`` -> datum merkezli yerel ENU ``(east_m, north_m)``."""
    m_lat, m_lon = wgs84_meters_per_deg(datum_lat_deg)
    return (
        (float(lon) - float(datum_lon_deg)) * m_lon,
        (float(lat) - float(datum_lat_deg)) * m_lat,
    )


def enu_to_ll(
    east_m: float, north_m: float, datum_lat_deg: float, datum_lon_deg: float
) -> tuple[float, float]:
    """Datum merkezli ENU ``(east_m, north_m)`` -> WGS84 ``(lat, lon)``."""
    m_lat, m_lon = wgs84_meters_per_deg(datum_lat_deg)
    return (
        float(datum_lat_deg) + float(north_m) / m_lat,
        float(datum_lon_deg) + float(east_m) / m_lon,
    )


def base_to_center_xy(
    x: float, y: float, yaw_rad: float, lateral_offset_y: float = BASE_TO_CENTER_Y
) -> tuple[float, float]:
    """``base_link`` konumunu aracın merkez eksenine (URDF ``y = -0.675``) taşır."""
    left_x = -math.sin(float(yaw_rad))
    left_y = math.cos(float(yaw_rad))
    return (
        float(x) + float(lateral_offset_y) * left_x,
        float(y) + float(lateral_offset_y) * left_y,
    )


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """İki GPS noktası arası yüzey mesafesi (metre, WGS-84 küresel yaklaşımı)."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
