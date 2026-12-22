#!/usr/bin/env python3
"""LiDAR yan boşluk ölçümü ve direksiyon kısıtı (saf fonksiyonlar, ROS'suz).

Neden: tünel çıkışındaki sağa dönüşte TURN modu tam kilit sağ isterken gövdenin
sağ-arka köşesi tünel duvarının ucuna giriyordu (tam_tur_4/5, boşluk -0.18 m).
Kamera "sola gel" diyordu ama TURN önceliği şeridi eziyor. Bu katman hangi mod
sürerse sürsün, gövdenin bir yanında LiDAR'ın gördüğü yapı çok yakınsa O YÖNE
verilen direksiyonu kısar. Harita/GPS gerektirmez; gerçek tünelde de çalışır.

Çerçeve: LiDAR çerçevesi (x ileri, y sol). LiDAR aracın orta ekseninde,
base_link'in 1.1873 m gerisinde (URDF). Gövde (çarpışma kutusu 2.6 x 1.5 m,
base_link'e göre x +0.05..-2.55) LiDAR çerçevesinde x = +1.24..-1.36, |y| <= 0.75.
"""

from collections import deque
import math

import numpy as np

BODY_HALF_WIDTH_M = 0.75
BODY_FRONT_X_M = 1.24          # LiDAR çerçevesinde gövde ön ucu
BODY_REAR_X_M = -1.36          # LiDAR çerçevesinde gövde arka ucu
# Kendi gövde/teker yansıma payı: base_link.STL |y|=0.725 m, ön teker göbeği 0.743 m,
# LiDAR Gauss gürültüsü stddev=0.02 m + dönüşte gövde yalpalaması -> |y|=0.75..0.78 m
# aralığında 0.00-0.02 m sahte öz-yansıma üretiyordu. |y| < half_width + self_margin
# öz-yansıma olarak elenir; gerçek boşluk yine half_width (0.75 m) referansıyla ölçülür.
SELF_HIT_MARGIN_M = 0.05


def side_clearance(
    pts: np.ndarray,
    *,
    half_width: float = BODY_HALF_WIDTH_M,
    self_margin: float = SELF_HIT_MARGIN_M,
    x_min: float = BODY_REAR_X_M - 0.2,
    x_max: float = BODY_FRONT_X_M + 0.8,
    z_min: float = -1.35,
    z_max: float = 0.0,
    max_range: float = 2.0,
    k: int = 3,
) -> tuple[float, float]:
    """Gövdenin sol ve sağ yanından en yakın yapıya boşluk (m), (sol, sağ).

    pts: N x 3 (x, y, z) LiDAR çerçevesi. Yan bölge: gövde boyu (+ önde 0.8 m,
    arkada 0.2 m), zeminden ~0.15 m ile ~1.5 m arası (z_min..z_max, LiDAR'a göre).
    Tek tük sahte noktaya karşı k'ıncı en küçük mesafe alınır. Bölgede yeterli
    nokta yoksa o yan için inf döner. Gövde izdüşümünün ve öz-yansıma payının
    içindeki noktalar (|y| < half_width + self_margin) yok sayılır.
    """
    if pts is None or len(pts) == 0:
        return math.inf, math.inf
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    m = (x >= x_min) & (x <= x_max) & (z > z_min) & (z < z_max)
    ys = y[m]
    min_abs_y = half_width + max(0.0, float(self_margin))
    left = ys[ys >= min_abs_y] - half_width
    right = -ys[ys <= -min_abs_y] - half_width

    def kth(arr: np.ndarray) -> float:
        arr = arr[arr <= max_range]
        if len(arr) < k:
            return math.inf
        return float(np.partition(arr, k - 1)[k - 1])

    return kth(left), kth(right)


class SideClearanceFilter:
    """Sol ve sağ yan boşluk için kayan medyan filtresi (tek-kare LiDAR sıçramalarını eler).

    Varsayılan 3 kare (20 Hz LiDAR'da ~50 ms): tek karelik sahte yakın ölçüm
    [inf, inf, 0.01] -> inf olarak bastırılır; gerçek yaklaşan duvar/koni 2. karede
    hemen geçer ([inf, 0.45, 0.40] -> 0.45).
    """

    def __init__(self, window: int = 3) -> None:
        w = max(1, int(window))
        if w % 2 == 0:
            w += 1
        self._window = w
        self._left: deque[float] = deque([math.inf] * w, maxlen=w)
        self._right: deque[float] = deque([math.inf] * w, maxlen=w)

    def reset(self) -> None:
        self._left = deque([math.inf] * self._window, maxlen=self._window)
        self._right = deque([math.inf] * self._window, maxlen=self._window)

    def update(self, left_m: float, right_m: float) -> tuple[float, float]:
        self._left.append(float(left_m))
        self._right.append(float(right_m))
        mid = self._window // 2
        return sorted(self._left)[mid], sorted(self._right)[mid]


def limit_steer_for_clearance(
    steer_ratio: float,
    left_m: float,
    right_m: float,
    *,
    stop_m: float = 0.25,
    start_m: float = 0.6,
) -> tuple[float, float]:
    """Yakın yana doğru direksiyonu kıs. steer_ratio: + = SAĞA (vehicle_controller oranı).

    Boşluk start_m'nin altına inince o yöne direksiyon doğrusal olarak azaltılır,
    stop_m ve altında o yöne hiç dönülmez (0'a kırpılır). Ters yöne direksiyon
    (yapıdan uzaklaşan) hiç değiştirilmez. Dönüş: (yeni_oran, ölçek 0..1).
    """
    if steer_ratio > 0.0:
        gap = right_m
    elif steer_ratio < 0.0:
        gap = left_m
    else:
        return steer_ratio, 1.0
    if not math.isfinite(gap) or gap >= start_m:
        return steer_ratio, 1.0
    if gap <= stop_m:
        return 0.0, 0.0
    scale = (gap - stop_m) / (start_m - stop_m)
    return steer_ratio * scale, scale
