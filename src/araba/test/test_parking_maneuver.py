#!/usr/bin/env python3
"""Park etme mantığı, direk yüksekliği, park giriş hız sınırı ve bitiş duruşu testleri."""
import math
import sys

import numpy as np

import _paths  # noqa: E402,F401

from deos_algorithms.geojson_mission_reader import MissionPoint, TaskType  # noqa: E402
from deos_algorithms.mission_manager import MissionManager  # noqa: E402
from deos_algorithms.waypoint_manager import GpsPosition, MissionPlan  # noqa: E402
from lidar_obstacle_node import LidarObstacleNode  # noqa: E402
from parking_logic import (  # noqa: E402
    CAMERA_FOCAL_PX,
    IMAGE_WIDTH_PX,
    MANEUVER_TRIGGER_M,
    PARK_CONFIRM_FRAMES,
    SIGN_PANEL_HEIGHT_M,
    ParkPhase,
    ParkingDetection,
    ParkingLogic,
)

ok = fail = 0


def check(name: str, cond: bool) -> None:
    global ok, fail
    print(f"  {'PASS' if cond else 'FAIL'} {name}")
    ok += int(bool(cond))
    fail += int(not cond)


# ── 1) Uzak park tabelası (25 m > APPROACH_TRIGGER_M) asla PARKED'a düşmez ──
pl = ParkingLogic()
st = pl.update([ParkingDetection(bbox_px=(600, 220, 640, 250), confidence=0.88,
                                 parking_allowed=True, estimated_distance_m=25.0)])
check("25 m uzaktaki park tabelası PARKED'a düşmez", st.phase == ParkPhase.WAITING and not st.complete and st.speed_ratio > 0)

# ── 2) Ufuk üstü tabela (y2 < 360) pinhole yükseklikle ön-tampon mesafesi kestirir ──
pl2 = ParkingLogic()
# d_cam=11.27 m -> d_bumper=10.0 m: 0.80 m tabela yüksekliği = 65.1 px
st2 = pl2.update([ParkingDetection(bbox_px=(700, 180, 765, 245.1), confidence=0.85,
                                   parking_allowed=True, estimated_distance_m=None)])
check(f"ufuk üstü tabela pinhole ile ~10 m (tampon) kestirildi ({st2.distance_m})",
      st2.distance_m is not None and 9.5 <= st2.distance_m <= 10.5)
check("sağdaki tabela için sağa (+) yumuşak direksiyon üretildi", 0.05 < st2.steering <= 0.65)

# ── 2b) Üst kenardan kırpılmış tabela (y1=0, küçük bbox_h ama geniş bbox_w=195 px -> d_bumper~2.5 m) ──
pl2b = ParkingLogic()
st2b = pl2b.update([ParkingDetection(bbox_px=(542, 0, 737, 65), confidence=0.88,
                                     parking_allowed=True, estimated_distance_m=None)])
check(f"üstten kırpılmış tabela bbox_w ile ~2.5 m kestirildi ({st2b.distance_m})",
      st2b.distance_m is not None and 2.2 <= st2b.distance_m <= 2.8)

# ── 2c) lidar_obstacle_node._log_cluster yol maskesi yokken (_seg_a=None) çökmez ──
ln_log = object.__new__(LidarObstacleNode)
ln_log._diag_stamp = -10.0
ln_log._pose_xy = np.array([10.0, -65.0])
ln_log._pose_yaw = -1.57
ln_log._seg_a = None
ln_log._now = lambda: 1.0
logged_msgs = []
class _LogStub:
    def info(self, m): logged_msgs.append(m)
ln_log.get_logger = lambda: _LogStub()
ln_log._log_cluster(np.array([[5.0, 0.0], [5.1, 0.1]]), None, None, False)
check("_log_cluster _seg_a=None iken çökmeden loglar", len(logged_msgs) == 1)

# ── 3) park_yapilmaz asla seçilmez (daha yakın olsa bile) ──
pl3 = ParkingLogic()
st3 = pl3.update([
    ParkingDetection(bbox_px=(620, 180, 720, 280), confidence=0.90, parking_allowed=False, estimated_distance_m=5.0),
    ParkingDetection(bbox_px=(800, 200, 860, 260), confidence=0.85, parking_allowed=True, estimated_distance_m=12.0),
])
check("park_yapilmaz (5m) yerine izinli park (12m) seçildi", st3.distance_m == 12.0 and st3.steering > 0.0)

# ── 4) LiDAR pole_min_z=0.35 ile park_yeri (z_lidar=+0.3..+1.0m) direk adayı olarak bulunur ──
class PubStub:
    def __init__(self): self.msgs = []
    def publish(self, m): self.msgs.append(m.data)

ln = object.__new__(LidarObstacleNode)
ln._eps = 0.5
ln._min_pts = 5
ln._max_dist = 20.0
ln._bumper_offset = 1.1873
ln._pole_min_z = 0.35
ln._pole_max_lat = 8.0
ln._pole_min_pts = 3
ln._pole_max_diam = 1.0
ln._pub_poles = PubStub()
# park_yeri_2 paneli: x_lidar=11.2, y=-2.0, z_lidar=0.36..1.00 (yerden 1.9..2.54 m)
import json
cloud = [[11.2, -2.0 + dy, z] for dy in (-0.3, 0.0, 0.3) for z in np.linspace(0.4, 1.0, 4)]
# koni (z_lidar=-1.0) ve araç tavanı (z_lidar=-0.05) elenmeli
cloud += [[6.0, 0.0, -1.0]] * 10 + [[8.0, 0.0, -0.05]] * 10
ln._publish_pole_candidates(np.array(cloud, dtype=np.float32))
poles = json.loads(ln._pub_poles.msgs[-1])
check("park_yeri tabelası (z_lidar 0.4..1.0m) LiDAR direk adayı bulundu", len(poles) == 1)

# ── 5) Yakın mesafede kamera tespiti düşerse ileri sürmez, durup onaylar ──
pl4 = ParkingLogic()
pl4.update([ParkingDetection(bbox_px=(610, 100, 670, 320), confidence=0.9, parking_allowed=True, estimated_distance_m=4.0)])
pl4.update([ParkingDetection(bbox_px=(610, 80, 670, 340), confidence=0.9, parking_allowed=True, estimated_distance_m=2.6)])
st_drop = pl4.update([])  # tabela üst kenardan çıktı
check("yakın mesafede kamera kaybında hız=0 (tabelaya çarpmaz)", st_drop.speed_ratio == 0.0 and not st_drop.no_eligible_spot)
for _ in range(PARK_CONFIRM_FRAMES):
    st_drop = pl4.update([])
check("yakın duruş onayı sonrası PARKED + complete=True", st_drop.phase == ParkPhase.PARKED and st_drop.complete)

# ── 6) Kapalı çevrim 2D Ackermann: (11.2,-62.0) -> park_yeri_2 (9.00,-77.66) ──
pl5 = ParkingLogic()
x, y, yaw = 11.2, -62.0, math.radians(-90.0)
delta = 0.0
dt = 0.1
tau = 0.6
sx, sy = 9.00, -77.66
completed = False
for _ in range(400):
    dx, dy = sx - x, sy - y
    c, s = math.cos(yaw), math.sin(yaw)
    dist_fwd = c * dx + s * dy
    lat_l = -s * dx + c * dy
    d_cam = dist_fwd + 1.2724
    u = IMAGE_WIDTH_PX / 2.0 - CAMERA_FOCAL_PX * (lat_l / max(0.5, d_cam))
    h_px = SIGN_PANEL_HEIGHT_M * CAMERA_FOCAL_PX / max(0.5, d_cam)
    dets = []
    if 0 <= u <= IMAGE_WIDTH_PX and dist_fwd > 0.5:
        dets.append(ParkingDetection(
            bbox_px=(u - h_px / 2, 220 - h_px / 2, u + h_px / 2, 220 + h_px / 2),
            confidence=0.88,
            parking_allowed=True,
            estimated_distance_m=dist_fwd,
        ))
    pst = pl5.update(dets)
    if pst.complete:
        completed = True
        break
    v = pst.speed_ratio * 3.0
    target_delta = -pst.steering * 0.5236
    delta += (target_delta - delta) * (dt / tau)
    x += v * math.cos(yaw) * dt
    y += v * math.sin(yaw) * dt
    yaw += (v / 1.675) * math.tan(delta) * dt

check("kapalı çevrim park_yeri_2 manevrası tamamlandı (complete=True)", completed)
check(f"araç cebin içinde durdu (x={x:.2f} vs 9.00, y={y:.2f} vs -75.16)",
      abs(x - sx) < 0.65 and -76.0 <= y <= -74.5)

# ── 7) MissionManager + WaypointManager: park_entry hız sınırı ve park sonrası tam duruş ──
plan = MissionPlan(points=[
    MissionPoint(index=0, point_id="p0", name="park_giris", task=TaskType.PARK_ENTRY,
                 lat=40.78947, lon=29.50903, heading_deg=180.0, speed_limit_ratio=1.0, arrival_radius_m=3.0),
    MissionPoint(index=1, point_id="p1", name="park", task=TaskType.PARK,
                 lat=40.78933, lon=29.50903, heading_deg=180.0, speed_limit_ratio=1.0, arrival_radius_m=3.0),
])
mm = MissionManager(plan)
ws1, dec1 = mm.update(GpsPosition(lat=40.78955, lon=29.50903, heading_deg=180.0), now_s=10.0)
check("park_entry yaklaşımında hız tavanı <= 0.5", dec1.speed_cap_ratio <= 0.5)
# park_entry'ye varış -> park'a geçer
mm.update(GpsPosition(lat=40.78947, lon=29.50903, heading_deg=180.0), now_s=11.0)
# park'a varış -> park_mode=True
ws2, dec2 = mm.update(GpsPosition(lat=40.78933, lon=29.50903, heading_deg=180.0), now_s=12.0)
check("park waypoint'inde park_mode=True", dec2.park_mode is True)
# park tamamlandı -> mission_complete=True ve speed_limit_ratio=0.0!
mm.notify_park_completed()
ws3, dec3 = mm.update(GpsPosition(lat=40.78933, lon=29.50903, heading_deg=180.0), now_s=15.0)
check("park sonrası mission_complete=True ve speed_limit_ratio=0.0 (durur)",
      ws3.mission_complete is True and ws3.speed_limit_ratio == 0.0)

print(f"\n{ok} PASS / {fail} FAIL")
sys.exit(1 if fail else 0)
