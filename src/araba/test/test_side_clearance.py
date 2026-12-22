#!/usr/bin/env python3
"""LiDAR yan boşluk ölçümü ve direksiyon kısıtı (side_clearance.py).

  1) side_clearance: yan duvar mesafesi, zemin/yüksek/arka nokta eleme, tek nokta gürültüsü
  2) limit_steer_for_clearance: yakın yana direksiyon kısılır, uzak yana dokunulmaz
"""
import math
import sys

import numpy as np

import _paths  # noqa: E402,F401

from side_clearance import (  # noqa: E402
    BODY_HALF_WIDTH_M,
    SELF_HIT_MARGIN_M,
    SideClearanceFilter,
    limit_steer_for_clearance,
    side_clearance,
)

ok = fail = 0


def check(n, c):
    global ok, fail
    print(f"  {'PASS' if c else 'FAIL'} {n}")
    ok += c
    fail += (not c)


def wall(y, x0=-1.5, x1=2.0, z=-0.3, n=40):
    xs = np.linspace(x0, x1, n)
    return np.column_stack([xs, np.full(n, y), np.full(n, z)])


HW = BODY_HALF_WIDTH_M

print("side_clearance")
l, r = side_clearance(wall(-(HW + 0.30)))
check("sağ duvar 0.30 m -> sağ=0.30, sol=inf", abs(r - 0.30) < 1e-6 and math.isinf(l))
l, r = side_clearance(wall(HW + 0.45))
check("sol duvar 0.45 m -> sol=0.45, sağ=inf", abs(l - 0.45) < 1e-6 and math.isinf(r))
l, r = side_clearance(np.vstack([wall(-(HW + 0.2), z=-1.5), wall(-(HW + 0.2), z=0.8)]))
check("zemin (z=-1.5) ve yüksek (z=+0.8) noktalar yok sayılır", math.isinf(l) and math.isinf(r))
l, r = side_clearance(wall(-(HW + 0.2), x0=-6.0, x1=-2.0))
check("gövdenin gerisindeki yapı yok sayılır", math.isinf(r))
l, r = side_clearance(wall(-(HW + 0.2), x0=4.0, x1=8.0))
check("gövdenin çok önündeki yapı yok sayılır (önden engel mantığının işi)", math.isinf(r))
stray = np.array([[0.0, -(HW + 0.05), -0.3]])
l, r = side_clearance(np.vstack([stray, wall(-(HW + 0.50))]))
check("tek sahte nokta (0.05 m) ölçümü bozmaz -> 0.50", abs(r - 0.50) < 1e-6)
l, r = side_clearance(np.array([[0.0, -0.3, -0.3]] * 10))
check("gövde izdüşümü içindeki noktalar yok sayılır", math.isinf(l) and math.isinf(r))
l, r = side_clearance(np.zeros((0, 3)))
check("boş bulut -> (inf, inf)", math.isinf(l) and math.isinf(r))

# Öz-yansıma payı: gövde kenarından 0.01-0.02 m taşan teker/gürültü noktaları elenir
l, r = side_clearance(wall(-(HW + 0.01)))
check("0.01 m öz-yansıma (teker/gürültü) elenir -> inf", math.isinf(r))
l, r = side_clearance(wall(HW + 0.02))
check("0.02 m sol öz-yansıma elenir -> inf", math.isinf(l))
l, r = side_clearance(wall(-(HW + SELF_HIT_MARGIN_M + 0.05)))
check("payın üstündeki gerçek yakın engel (0.10 m) sapmasız ölçülür", abs(r - (SELF_HIT_MARGIN_M + 0.05)) < 1e-6)

print("SideClearanceFilter (3-kare medyan)")
flt = SideClearanceFilter(window=3)
l1, r1 = flt.update(math.inf, 0.15)
check("tek-kare 0.15 m sıçrama bastırılır -> inf", math.isinf(r1))
l2, r2 = flt.update(math.inf, math.inf)
check("sıçrama sonrası temiz kare -> inf", math.isinf(r2))
flt.update(math.inf, 0.45)
_, r3 = flt.update(math.inf, 0.40)
check("gerçek engel 2. karede hemen geçer -> 0.45", abs(r3 - 0.45) < 1e-6)
_, r4 = flt.update(math.inf, 0.35)
check("yaklaşan engel izlenir -> 0.40", abs(r4 - 0.40) < 1e-6)
_, r5 = flt.update(0.01, 0.32)
check("diğer yanda tek-kare 0.01 m sıçrama bastırılır", math.isinf(flt.update(math.inf, 0.30)[0]))
_, r6 = flt.update(math.inf, math.inf)
_, r7 = flt.update(math.inf, math.inf)
check("engel geçince 2 temiz karede açılır -> inf", math.isinf(r7))

print("limit_steer_for_clearance (+ = SAĞA)")
s, k = limit_steer_for_clearance(1.0, math.inf, 0.20)
check("sağa tam kilit, sağ boşluk 0.20 -> 0", s == 0.0 and k == 0.0)
s, k = limit_steer_for_clearance(1.0, math.inf, 0.425)
check("sağ boşluk 0.425 (eşiklerin ortası) -> 0.5", abs(s - 0.5) < 1e-9 and abs(k - 0.5) < 1e-9)
s, k = limit_steer_for_clearance(1.0, math.inf, 0.80)
check("sağ boşluk 0.80 (>start) -> dokunulmaz", s == 1.0 and k == 1.0)
s, k = limit_steer_for_clearance(-0.7, math.inf, 0.10)
check("SOLA direksiyon, yakın yan SAĞ -> dokunulmaz (yapıdan uzaklaşıyor)", s == -0.7 and k == 1.0)
s, k = limit_steer_for_clearance(-0.8, 0.10, math.inf)
check("sola direksiyon, sol boşluk 0.10 -> 0", s == 0.0 and k == 0.0)
s, k = limit_steer_for_clearance(0.0, 0.1, 0.1)
check("düz direksiyon -> dokunulmaz", s == 0.0 and k == 1.0)

print(f"\n{ok} PASS, {fail} FAIL")
sys.exit(1 if fail else 0)
