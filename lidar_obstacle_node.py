#!/usr/bin/env python3
"""
lidar_obstacle_node — LiDAR nokta bulutundan engel tespiti (SİM UYARLAMASI).

Kaynak: DEOS_MimariDev/perception/sensor_fusion/lidar_obstacle_node.py
Kümeleme (euclidean cluster), koridor filtresi, çap-tabanlı sınıflandırma ve
JSON çıktı SÖZLEŞMESİ mimariyle birebir aynıdır. Sim için değişenler:
  1. Topic'ler: deos_topic_layout yerine sim köprüsündeki '/lidar/scan/points'
     girişi ve '/perception/lidar_obstacles' çıkışı (parametreyle değiştirilebilir).
  2. _unpack_xyz vektörize edildi (numpy strided) — mimarideki nokta-başına
     struct.unpack döngüsü Gazebo'nun büyük bulutlarında/WSL'de çok yavaş kalır.
  3. Zemin filtresi (min_z_m): sim lidar'ı 16 kanallı 3B (±15° dikey) — alt
     kanalların zemine çarpan halkaları kümelenip sahte "barrier" üretiyordu
     (tam önde 4.5m'de kalıcı road_blocked). Sensör ~1.19m yükseklikte, zemin
     sensör çerçevesinde z≈-1.5; z>-1.35 (zeminden ~15cm üstü) engel sayılır.
  4. Öne-referans ofseti (bumper_offset_m=1.1873): lidar araçta ARKAYA montelidir
     (URDF x=-1.1873) — mesafeler lidar'dan ölçülünce ObstacleLogic'in 1.5 m acil
     bandı tampon temasına denk geliyordu (bariyer çarpması). Mimari bunu pcl_ros
     voxel filtresinin `output_frame: base_link` dönüşümüyle çözer (mesafeler araç
     çerçevesinde); simde aynı referansa x ofsetiyle çevrilir. base_link orijini
     ön aksın 0.36 m önünde ≈ aracın burnu — yani mesafeler fiilen tampondan.
  5. YOL MASKESİ kapısı (centerlines_file + road_halfwidth_m): koridor araca göre
     düz bir kutu olduğundan virajda yol DIŞINI tarar — durak/levha yapıları
     "önümde engel" olup aracı kilitliyordu.
     Kümenin dünya konumu (odom pozu + yaw + lidar ofseti) hesaplanır; çizili yol
     merkez çizgilerine road_halfwidth_m'den uzaksa YOL DIŞI sayılır ve hiç
     yayınlanmaz. Odom/harita yoksa filtre devre dışı (fail-open).
  6. KAMERA ŞERİT-MASKESİ kapısı (lane_mask_topic): lane_test_node'un ego-şerit
     segmentasyon maskesi + kamera iç parametreleriyle kümenin zemin noktası
     görüntüye projeksiyonlanır; nokta maskede değilse "şerit dışı" oyu. Gerçek
     araçta harita/GPS'ten bağımsız çalışan kapı budur. OY BİRLEŞTİRME: her kapı
     yol-içi/yol-dışı/çekimser döner; küme yalnızca EN AZ BİR kapı oy verip
     HİÇBİRİ "yol içi" demediyse elenir (tek kapının yanlış vetosu engeli
     gizleyemez; ikisi de çekimserse her şey engel sayılır — fail-open).

Çıktı: String topic, JSON liste:
  [{"kind": "cone|unknown|barrier", "confidence": 0.7,
    "distance_m": ..., "lateral_m": ..., "bbox_px": null}, ...]
perception_pipeline_node bunu LidarObstacle'a çevirip fuse(lidar=...) ile
engel mantığına besler; speed_controller acil freni zaten dinliyor.
"""

import json
import math
import os
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import numpy as np
try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, NavSatFix, PointCloud2
from std_msgs.msg import String

from geo_utils import BASE_TO_CENTER_Y, ll_to_enu_m

_UNSET = object()


class LidarObstacleNode(Node):
    def __init__(self):
        super().__init__("lidar_obstacle_node")

        self.declare_parameter("cluster_epsilon_m", 0.5)
        self.declare_parameter("cluster_min_points", 5)
        self.declare_parameter("max_distance_m", 20.0)
        self.declare_parameter("corridor_half_width_m", 3.0)
        self.declare_parameter("min_z_m", -1.35)
        # Üst yükseklik sınırı: trafik tabelaları direk üstünde yüksek panel taşır
        # (yer üstü ~1.5-2.5 m); araç yolda olmasalar bile bunları engel sayıp
        # kaçınmaya çalışıyordu. Koniler alçak (~0.5 m). Zemin z≈-1.5; max_z=-0.5 ≈
        # yerden ~1.0 m: koni/yaya-alt/bariyer-alt noktaları kalır, yüksek panel
        # noktaları elenir. Sınıflandırma yalnız yatay çaptan olduğundan yükseklik
        # bandını daraltmak sınıfı bozmaz. (Direk adayları ayrı topic'te.)
        self.declare_parameter("max_z_m", -0.5)
        self.declare_parameter("bumper_offset_m", 1.1873)  # lidar -> base_link (URDF x, mimari konvansiyonu)
        # Yol maskesi (docstring 5): boş bırakılırsa filtre pasif
        self.declare_parameter("centerlines_file", "")
        # Eşik dünya SDF nesneleriyle doğrulandı: gerçek engeller merkez çizgisine
        # ≤1.17 m, yol mobilyası (tabela/durak/tünel) ≥1.73 m — 1.45 iki sınıfın tam
        # ortası, iki yöne de ~0.3 m pay bırakır.
        self.declare_parameter("road_halfwidth_m", 1.45)  # merkez çizgisine bu mesafe = yol içi
        self.declare_parameter("datum_lat", 40.7899)      # world SDF / final_odom ile aynı datum
        self.declare_parameter("datum_lon", 29.5089)
        # DİKKAT: /odom SPAWN-göreli — dünya (datum-ENU) pozu final_odom'dan gelir
        self.declare_parameter("odom_topic", "/localization/odom/final")
        # Kamera şerit-maskesi kapısı (docstring 6)
        self.declare_parameter("lane_mask_topic", "/perception/lane_mask")
        self.declare_parameter("camera_info_topic", "/camera/camera_info")
        # lane_test ROI dikey bandı (0.60h–0.88h): projeksiyon bunun dışına
        # düşerse maske orada zaten boştur -> kamera kapısı çekimser kalır
        self.declare_parameter("lane_roi_top_ratio", 0.62)
        self.declare_parameter("lane_roi_bot_ratio", 0.86)
        # Sim köprüsü topic'leri (mimaride deos_topic_layout'tan gelir)
        self.declare_parameter("cloud_topic", "/lidar/scan/points")
        self.declare_parameter("lidar_obstacles_topic", "/perception/lidar_obstacles")
        # Direk adayları (trafik ışığı mesafesi için): ışık direği yol kenarında
        # olduğundan koridor/yol kapıları onu eler;
        # kapılardan önce yüksek noktalardan çıkarılan ham aday listesi ayrı
        # topic'te yayınlanır, perception_pipeline kamera bbox'ıyla eşleştirir.
        self.declare_parameter("pole_candidates_topic", "/perception/pole_candidates")
        self.declare_parameter("pole_min_z_m", 1.2)        # lidar'a göre; ~1.75 m yer üstü (araç/yaya çatısı üstü)
        self.declare_parameter("pole_max_lateral_m", 8.0)  # aday arama bandı (koridordan geniş)
        self.declare_parameter("pole_min_points", 3)       # direk ince: az nokta yeter
        self.declare_parameter("pole_max_diameter_m", 1.0) # direk+lamba gövdesi ince kalmalı

        self._eps = float(self.get_parameter("cluster_epsilon_m").value)
        self._min_pts = int(self.get_parameter("cluster_min_points").value)
        self._max_dist = float(self.get_parameter("max_distance_m").value)
        self._corridor_hw = float(self.get_parameter("corridor_half_width_m").value)
        self._min_z = float(self.get_parameter("min_z_m").value)
        self._max_z = float(self.get_parameter("max_z_m").value)
        self._bumper_offset = float(self.get_parameter("bumper_offset_m").value)
        self._road_hw = float(self.get_parameter("road_halfwidth_m").value)
        self._pole_min_z = float(self.get_parameter("pole_min_z_m").value)
        self._pole_max_lat = float(self.get_parameter("pole_max_lateral_m").value)
        self._pole_min_pts = int(self.get_parameter("pole_min_points").value)
        self._pole_max_diam = float(self.get_parameter("pole_max_diameter_m").value)
        # Lidar'ın base_link'teki (x, y) konumu — küme dünya konumu hesabı için (URDF)
        self._lidar_off = np.array([-1.1873, BASE_TO_CENTER_Y])

        # Araç pozu (yol maskesi için): KONUM /gps/fix -> datum-ENU, YÖN /odom yaw.
        # (odom/final konum yayınlamıyor — bkz. _odom_cb notu)
        self._pose_xy: np.ndarray | None = None
        self._pose_yaw: float = 0.0
        self._pose_stamp: float = -float("inf")
        self._diag_stamp: float = -float("inf")   # KUME teşhis logu kısıtlaması
        self._datum_lat = float(self.get_parameter("datum_lat").value)
        self._datum_lon = float(self.get_parameter("datum_lon").value)

        # Kamera kapısı durumu (URDF: cam_sensor base_link'te, rpy 0)
        self._cam_off = np.array([-1.2724, BASE_TO_CENTER_Y, 0.94789])
        self._cam_fx = self._cam_fy = self._cam_cx = self._cam_cy = 0.0
        self._cam_w = self._cam_h = 0
        self._lane_mask: np.ndarray | None = None
        self._lane_mask_stamp: float = -float("inf")
        self._roi_top = float(self.get_parameter("lane_roi_top_ratio").value)
        self._roi_bot = float(self.get_parameter("lane_roi_bot_ratio").value)

        # ── Kolon testi (iki korumalı) ──
        # Kümenin üstünde yüksek nokta varsa dikey yapıdır (tabela/direk) -> statik engel
        # değil. Koni bandın üstüne çıkmaz. İki koruma, veto'nun yanlışlıkla koniyi
        # elemesini engeller (yoksa koni son yaklaşmada elenip çarpılıyor):
        #  1) Şerit-içi engeli asla eleme: |yanal| < in_lane_lat_m ise koru (koni şerit
        #     içinde ~0.8 m; tabela yol kenarında >1.2 m). Poz gerektirmez.
        #  2) Onaylanmış engeli eleme: son confirm_hold_s içinde engel olarak yayınlanan
        #     bir dünya konumuna yakın küme vetolanamaz.
        self.declare_parameter("column_enable", True)
        self.declare_parameter("column_radius_m", 0.3)      # direk kalınlığı civarı (dar)
        self.declare_parameter("column_min_points", 2)
        self.declare_parameter("column_in_lane_lat_m", 1.2)  # bu yanaldan içerisi = koru
        self.declare_parameter("column_confirm_hold_s", 3.0)
        self.declare_parameter("column_confirm_radius_m", 1.0)
        self._column_enable = bool(self.get_parameter("column_enable").value)
        self._column_radius_m = float(self.get_parameter("column_radius_m").value)
        self._column_min_pts = int(self.get_parameter("column_min_points").value)
        self._column_in_lane_lat = float(self.get_parameter("column_in_lane_lat_m").value)
        self._column_confirm_hold = float(self.get_parameter("column_confirm_hold_s").value)
        self._column_confirm_r = float(self.get_parameter("column_confirm_radius_m").value)
        self._tall_xy: np.ndarray | None = None
        self._recent_obstacles: list[tuple[np.ndarray, float]] = []  # (dünya xy, zaman)


        # Yol maskesi segmentleri (ENU, datum merkezli) — yoksa filtre pasif
        self._seg_a: np.ndarray | None = None
        self._seg_ab: np.ndarray | None = None
        self._seg_len2: np.ndarray | None = None
        cl_file = str(self.get_parameter("centerlines_file").value)
        if cl_file:
            try:
                self._load_road_mask(cl_file)
            except Exception as e:
                self.get_logger().error(f"yol maskesi yüklenemedi ({cl_file}): {e} — filtre pasif")

        self.create_subscription(
            PointCloud2, str(self.get_parameter("cloud_topic").value), self._cloud_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, str(self.get_parameter("odom_topic").value), self._odom_cb, qos_profile_sensor_data
        )
        self.create_subscription(NavSatFix, "/gps/fix", self._gps_cb, qos_profile_sensor_data)
        self.create_subscription(
            Image, str(self.get_parameter("lane_mask_topic").value), self._lane_mask_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, str(self.get_parameter("camera_info_topic").value), self._caminfo_cb, qos_profile_sensor_data
        )
        self._pub = self.create_publisher(String, str(self.get_parameter("lidar_obstacles_topic").value), 10)
        self._pub_poles = self.create_publisher(
            String, str(self.get_parameter("pole_candidates_topic").value), 10
        )
        self.get_logger().info(
            "lidar_obstacle_node (yuv_dene2) ready"
            + (f" — yol maskesi aktif ({len(self._seg_a)} segment, ±{self._road_hw}m)"
               if self._seg_a is not None else " — yol maskesi PASİF")
        )

    def _load_road_mask(self, path: str) -> None:
        """Centerlines GeoJSON'daki tüm LineString'leri datum-merkezli WGS84 ENU
        segmentlerine çevirir (sim dünya koordinatları bu ENU ile çakışıktır)."""
        lat0 = float(self.get_parameter("datum_lat").value)
        lon0 = float(self.get_parameter("datum_lon").value)

        with open(path) as f:
            gj = json.load(f)
        a_list, b_list = [], []
        for feat in gj.get("features", []):
            geom = feat.get("geometry") or {}
            if geom.get("type") != "LineString":
                continue
            coords = geom.get("coordinates") or []
            pts = [ll_to_enu_m(float(c[1]), float(c[0]), lat0, lon0) for c in coords]
            for p, q in zip(pts, pts[1:]):
                a_list.append(p)
                b_list.append(q)
        if not a_list:
            raise ValueError("LineString segmenti bulunamadı")
        self._seg_a = np.array(a_list)
        ab = np.array(b_list) - self._seg_a
        self._seg_ab = ab
        self._seg_len2 = np.maximum((ab * ab).sum(axis=1), 1e-9)

    def _odom_cb(self, msg: Odometry) -> None:
        """KONUM + YÖNELİM buradan (/localization/odom/final).

        TARİHÇE — bu iki kez değişti, ikisinin de sebebi kayıtlı olsun:
        * Koşu-24: konum buradan alınıyordu ama o zamanki lokalizasyon hattı (EKF)
          poz olarak (0,0) yayınlıyordu -> kümelerin dünya konumu çöp -> yol maskesi
          gerçek konileri "yol dışı" sayıp eliyordu. Çare olarak konum HAM GPS'e
          (/gps/fix) alınmıştı.
        * Koşu-40: EKF hattı terk edildi, final_odom (GPS+IMU+odom füzyonu) devrede
          ve KONUM YAYINLIYOR. Ham GPS ise simde 1 Hz: araç ~2 m/s giderken poz
          yarım-bir saniye bayat kalıyor ve kümeler dünyada ~1 m KAYIK çıkıyordu.
          Ölçüldü: gerçek koni (28.0, 24.8) -> hesaplanan (28.8, 25.5); yola uzaklık
          0.80 yerine 1.50 çıkıp 1.45 eşiğini KIL PAYI aşıyor ve koni ELENİYORDU.
          Füzyonlu poz hem taze (~3 Hz + ölü hesap) hem doğru -> konum tekrar buradan.
        """
        p = msg.pose.pose.position
        self._pose_xy = np.array([float(p.x), float(p.y)])
        self._pose_stamp = self._now()
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self._pose_yaw = math.atan2(siny, cosy)

    def _gps_cb(self, msg: NavSatFix) -> None:
        """YEDEK dünya konumu: yalnız füzyonlu poz (odom/final) taze değilse.

        Ham GPS simde bayat kaldığından birincil değildir; ancak odom/final henüz
        gelmediyse veya kesildiyse devreye girer ki yol maskesi büsbütün körelmesin.
        """
        if math.isfinite(self._pose_stamp) and (self._now() - self._pose_stamp) < 2.0:
            return                      # füzyonlu poz taze — ham GPS'e gerek yok
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)):
            return
        x, y = ll_to_enu_m(float(msg.latitude), float(msg.longitude), self._datum_lat, self._datum_lon)
        self._pose_xy = np.array([x, y])
        self._pose_stamp = self._now()

    def _caminfo_cb(self, msg: CameraInfo) -> None:
        self._cam_fx = float(msg.k[0])
        self._cam_cx = float(msg.k[2])
        self._cam_fy = float(msg.k[4])
        self._cam_cy = float(msg.k[5])
        self._cam_w = int(msg.width)
        self._cam_h = int(msg.height)

    def _lane_mask_cb(self, msg: Image) -> None:
        try:
            try:
                arr = np.frombuffer(msg.data, dtype=np.uint8)
            except TypeError:
                arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            arr = arr.reshape(msg.height, msg.step)[:, : msg.width]
            self._lane_mask = arr
            self._lane_mask_stamp = self._now()
        except Exception:
            self._lane_mask = None

    def _dist_to_road_m(self, p_world: np.ndarray) -> float:
        """Nokta -> en yakın merkez çizgisi segmenti mesafesi (m)."""
        ap = p_world - self._seg_a
        t = np.clip((ap * self._seg_ab).sum(axis=1) / self._seg_len2, 0.0, 1.0)
        diff = ap - t[:, None] * self._seg_ab
        return math.sqrt(float((diff * diff).sum(axis=1).min()))

    def _now(self) -> float:
        """SİM saati (s). Tazelik eşikleri sensörlerin SİM hızıyla aynı
        birimde olmalı — duvar saatinde RTF düşünce her şey bayat görünür."""
        if getattr(self, "_clock", None) is not None:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _log_cluster(self, cl: np.ndarray, rv, cv, dropped: bool, *, world_xy=_UNSET) -> None:
        """Her kümeyi araç çerçevesinde + dünya çerçevesinde + kapı oylarıyla logla.
        Yalnız 15 m içindekiler ve saniyede en fazla bir kez (log seli olmasın)."""
        d = float(np.min(cl[:, 0]))
        if d > 15.0:
            return
        now = self._now()
        if now - self._diag_stamp < 0.5:
            return
        self._diag_stamp = now
        lat = float(np.mean(cl[:, 1]))
        lo, hi = float(np.min(cl[:, 1])), float(np.max(cl[:, 1]))
        wtxt = "poz-yok"
        w = None
        if world_xy is not _UNSET:
            w = world_xy
        elif self._pose_xy is not None:
            c, s = math.cos(self._pose_yaw), math.sin(self._pose_yaw)
            cen = cl[:, :2].mean(axis=0) + self._lidar_off
            w = self._pose_xy + np.array([c * cen[0] - s * cen[1],
                                          s * cen[0] + c * cen[1]])
        if w is not None:
            if self._seg_a is not None:
                wtxt = (f"dunya=({w[0]:.1f},{w[1]:.1f}) yol_mesafe="
                        f"{self._dist_to_road_m(w):.2f}")
            else:
                wtxt = f"dunya=({w[0]:.1f},{w[1]:.1f})"
        self.get_logger().info(
            f"KUME d={d:.1f} lat={lat:+.2f} [{lo:+.2f}..{hi:+.2f}] {wtxt} "
            f"yol_oy={rv} kam_oy={cv} {'ELENDI' if dropped else 'tutuldu'}")

    def _road_vote(self, cl_xy: np.ndarray, *, world_xy=_UNSET) -> bool | None:
        """Harita kapısı oyu: True=yol içi, False=yol dışı, None=çekimser (veri yok)."""
        if self._seg_a is None:
            return None
        if world_xy is _UNSET:
            world = self._cluster_world_xy(cl_xy)
        else:
            world = world_xy
        if world is None:
            return None
        return bool(self._dist_to_road_m(world) <= self._road_hw)

    def _cluster_world_xy(self, cl_xy: np.ndarray) -> np.ndarray | None:
        """Kümenin dünya (datum-ENU) konumu — poz taze değilse None."""
        if self._pose_xy is None or (self._now() - self._pose_stamp) > 3.0:
            return None
        centroid = cl_xy.mean(axis=0) + self._lidar_off  # base_link
        c, s = math.cos(self._pose_yaw), math.sin(self._pose_yaw)
        return self._pose_xy + np.array(
            [c * centroid[0] - s * centroid[1], s * centroid[0] + c * centroid[1]])

    def _remember_obstacle(self, cl_xy: np.ndarray, *, world_xy=_UNSET) -> None:
        """Engel olarak yayınlanan kümenin dünya konumunu + zamanını sakla (koruma 2)."""
        w = self._cluster_world_xy(cl_xy) if world_xy is _UNSET else world_xy
        if w is None:
            return
        now = self._now()
        self._recent_obstacles = [
            (p, t) for (p, t) in self._recent_obstacles
            if now - t <= self._column_confirm_hold]
        self._recent_obstacles.append((w, now))

    def _column_vote(self, cl_xy: np.ndarray, road_vote: bool | None = None, *, world_xy=_UNSET) -> bool:
        """Küme dikey yapı (tabela/direk/tünel duvarı) mı -> True = statik engel DEĞİL.
        İKİ KORUMA koninin elenmesini önler; ancak road_vote=False (harita yol-dışı
        teyidi) varsa KORUMA 1 devre dışı kalır ki yol dışı tünel/köprü duvarı
        |lat|<1.2 m içine düşse bile vetolanabilsin."""
        if not self._column_enable or self._tall_xy is None or len(self._tall_xy) == 0:
            return False
        cen = cl_xy.mean(axis=0)
        # KORUMA 1 — ŞERİT İÇİ: yanalı küçükse VE harita yol-dışı demediyse ASLA veto etme (koni).
        if road_vote is not False and abs(float(cen[1])) < self._column_in_lane_lat:
            return False
        # KORUMA 2 — ONAYLANMIŞ ENGEL: son karelerde engel yayınlanan bir konuma
        # yakınsa veto etme (koni 9 kare onaylanmıştı, tabela hiç onaylanmaz).
        w = self._cluster_world_xy(cl_xy) if world_xy is _UNSET else world_xy
        if w is not None and self._recent_obstacles:
            now = self._now()
            r_confirm_2 = self._column_confirm_r * self._column_confirm_r
            wx, wy = float(w[0]), float(w[1])
            for (p, t) in self._recent_obstacles:
                if now - t <= self._column_confirm_hold:
                    dx = wx - float(p[0])
                    dy = wy - float(p[1])
                    if (dx * dx + dy * dy) < r_confirm_2:
                        return False
        # Yüksek-nokta testi: kümenin dar yarıçapında en az N yüksek nokta var mı?
        r2 = self._column_radius_m ** 2
        d2 = ((self._tall_xy - cen[:2]) ** 2).sum(axis=1)
        if int((d2 < r2).sum()) >= self._column_min_pts:
            return True
        # Uzun yol-dışı duvar fallback: küme uzunsa merkezi seyrek halkalar arasında
        # kalabilir; örneklenmiş küme noktalarının dar yarıçapında yüksek nokta ara.
        if road_vote is False and len(cl_xy) >= 2:
            span = float(max(np.ptp(cl_xy[:, 0]), np.ptp(cl_xy[:, 1])))
            if span > 0.6:
                step = max(1, len(cl_xy) // 16)
                sample = cl_xy[::step, :2]
                diff = self._tall_xy[:, None, :] - sample[None, :, :]
                min_d2 = (diff * diff).sum(axis=2).min(axis=1)
                if int((min_d2 < r2).sum()) >= self._column_min_pts:
                    return True
        return False

    def _camera_vote(self, cl_xy: np.ndarray) -> bool | None:
        """Kamera şerit-maskesi oyu: kümenin zemin noktası görüntüye projeksiyonlanır.
        True=şerit maskesinde, False=maske dışında, None=çekimser (veri yok /
        görüş veya ROI dışı / kameraya çok yakın)."""
        if self._lane_mask is None or self._cam_fx <= 0.0:
            return None
        if (self._now() - self._lane_mask_stamp) > 1.0:
            return None
        cb = cl_xy.mean(axis=0) + self._lidar_off  # base_link, zemin noktası (z=0)
        px = float(cb[0] - self._cam_off[0])       # kamera çerçevesi: x ileri
        py = float(cb[1] - self._cam_off[1])       # y sol
        pz = float(-self._cam_off[2])              # zemin, kameranın altında
        if px < 1.5:
            return None  # kameraya çok yakın/arkada: projeksiyon güvenilmez
        u = self._cam_cx - self._cam_fx * (py / px)
        v = self._cam_cy - self._cam_fy * (pz / px)
        mh, mw = self._lane_mask.shape
        if self._cam_w > 0 and self._cam_h > 0 and (mw != self._cam_w or mh != self._cam_h):
            u *= mw / float(self._cam_w)   # maske küçültülmüşse ölçekle
            v *= mh / float(self._cam_h)
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < mw):
            return None  # yatay görüş dışı
        if not (self._roi_top * mh <= vi <= self._roi_bot * mh):
            return None  # lane ROI bandı dışı: maske orada zaten boş, oy verme
        du = max(3, int(mw * 0.03))
        dv = max(3, int(mh * 0.04))
        win = self._lane_mask[max(0, vi - dv): min(mh, vi + dv + 1),
                              max(0, ui - du): min(mw, ui + du + 1)]
        return bool((win > 0).any())

    def _cloud_cb(self, msg: PointCloud2) -> None:
        pts = self._unpack_xyz_filtered(msg)
        if pts is None or len(pts) == 0:
            self._pub.publish(String(data="[]"))
            self._pub_poles.publish(String(data="[]"))
            return

        # ── Yanal (y) dönüşümü yok — lidar zaten araç merkezinde ──
        # URDF'e göre sol tekerler y=+0.068/+0.001, sağ tekerler y=-1.418/-1.351 ->
        # aracın merkez ekseni y=-0.675. Lidar/kamera/GPS de tam y=-0.675'te. Yani
        # base_link aracın merkezinde değil (sol teker hizasında), ama lidar merkez
        # eksende. Dolayısıyla ham lidar y'si zaten araç merkezine göredir ve doğrudur;
        # bunu base_link'e çevirmeye kalkmak 0.68 m'lik bir kayma üretir. x ise base_link'e
        # çevrilir (aşağıda bumper_offset ile). Kapılar (yol/kamera) küme merkezini
        # base_link'e çevirir: cl + _lidar_off.

        # Direk adayları koridor/yol kapılarından ÖNCE (ham buluttan) çıkar
        self._publish_pole_candidates(pts)

        # KOLON TESTİ için engel bandının ÜSTÜNDEKİ noktalar (koridor içi)
        if self._column_enable:
            tall_mask = (
                (pts[:, 0] > 0.3)
                & (pts[:, 0] < self._max_dist)
                & (np.abs(pts[:, 1]) < self._corridor_hw)
                & (pts[:, 2] > self._max_z)
                & (pts[:, 2] < self._max_z + 1.2)
            )
            self._tall_xy = pts[tall_mask, :2] if bool(tall_mask.any()) else None

        mask = (
            (pts[:, 0] > 0.3)
            & (pts[:, 0] < self._max_dist)
            & (np.abs(pts[:, 1]) < self._corridor_hw)
            & (pts[:, 2] > self._min_z)
            & (pts[:, 2] < self._max_z)   # yüksek tabela panellerini ele (alçak koni kalır)
        )
        pts = pts[mask]
        if len(pts) == 0:
            self._pub.publish(String(data="[]"))
            return

        clusters = self._euclidean_cluster(pts[:, : 2])
        obstacles = []
        for cl in clusters:
            # Yol-içi kapıları (docstring 5-6): oy veren kapılardan hiçbiri
            # "yol içi" demiyorsa küme engel DEĞİLDİR — hiç yayınlanmaz.
            # (En az bir True -> tut; hepsi çekimser -> tut; aksi hâlde ele.)
            # KOLON VETOSU (harita yol-dışı oyuyla): dikey yapı (tabela/direk/duvar) mı?
            # İki koruma koninin elenmesini önler (bkz. __init__).
            world_xy = self._cluster_world_xy(cl)
            rv = self._road_vote(cl, world_xy=world_xy)
            if self._column_vote(cl, road_vote=rv, world_xy=world_xy):
                self._log_cluster(cl, rv, None, True, world_xy=world_xy)
                continue
            cv = self._camera_vote(cl)
            votes = [v for v in (rv, cv) if v is not None]
            dropped = bool(votes) and not any(votes)
            # Teşhis logu: kümenin araç-göreli konumu + hangi kapının elediği.
            self._log_cluster(cl, rv, cv, dropped, world_xy=world_xy)
            if dropped:
                continue
            # Mesafe ön tampondan: lidar arkaya monteli (URDF x=-1.1873, bkz. docstring 4)
            dist = max(0.0, float(np.min(cl[:, 0])) - self._bumper_offset)
            lat = float(np.mean(cl[:, 1]))
            diameter = float(max(np.max(cl[:, 0]) - np.min(cl[:, 0]), np.max(cl[:, 1]) - np.min(cl[:, 1])))
            obstacles.append(
                {
                    "kind": self._classify(diameter),
                    "confidence": 0.7,
                    "distance_m": dist,
                    "lateral_m": lat,
                    # Kümenin gerçek yanal sınırları: boşluk-takibi kaçınması engeli
                    # ortalama noktayla değil kapladığı bantla şişirir — geniş bariyerde
                    # ortalama tek başına yanıltıcı. Ek anahtar; eski tüketiciler
                    # (perception_fusion) yok sayar.
                    "lateral_min_m": float(np.min(cl[:, 1])),
                    "lateral_max_m": float(np.max(cl[:, 1])),
                    "bbox_px": None,
                }
            )
            # ONAY KAYDI (koruma 2): bu küme ENGEL olarak yayınlandı — dünya konumunu
            # kaydet ki sonraki karelerde kolon vetosu onu silemesin.
            self._remember_obstacle(cl, world_xy=world_xy)

        self._pub.publish(String(data=json.dumps(obstacles) if obstacles else "[]"))

    def _publish_pole_candidates(self, pts: np.ndarray) -> None:
        """Yüksek (z > pole_min_z) noktalardan ince dikey yapı kümeleri: trafik
        ışığı/levha direkleri. Araç ve yaya bu yüksekliğe ulaşmaz; mesafe bilgisi
        perception_pipeline'da ışık bbox'ının bakış yönüyle eşleştirilir."""
        m = (
            (pts[:, 0] > 0.3)
            & (pts[:, 0] < self._max_dist)
            & (np.abs(pts[:, 1]) < self._pole_max_lat)
            & (pts[:, 2] > self._pole_min_z)
        )
        high = pts[m]
        poles = []
        if len(high) >= self._pole_min_pts:
            for cl in self._euclidean_cluster(high, min_pts=self._pole_min_pts):
                diam = float(
                    max(np.max(cl[:, 0]) - np.min(cl[:, 0]), np.max(cl[:, 1]) - np.min(cl[:, 1]))
                )
                if diam > self._pole_max_diam:
                    continue
                poles.append(
                    {
                        "distance_m": max(0.0, float(np.min(cl[:, 0])) - self._bumper_offset),
                        "lateral_m": float(np.mean(cl[:, 1])),
                        "z_max_m": float(np.max(cl[:, 2])),
                    }
                )
        self._pub_poles.publish(String(data=json.dumps(poles) if poles else "[]"))

    @staticmethod
    def _classify(diameter: float) -> str:
        if diameter < 0.4:
            return "cone"
        if diameter < 1.5:
            return "unknown"
        return "barrier"

    def _euclidean_cluster(self, pts_xy: np.ndarray, min_pts: int | None = None) -> list[np.ndarray]:
        """Kümeleme her zaman (x, y) düzleminde yapılır; girdi (N,2) veya (N,3)
        olabilir (fazla sütunlar — ör. z — küme satırlarıyla birlikte döner)."""
        if len(pts_xy) == 0:
            return []
        if min_pts is None:
            min_pts = self._min_pts
        if len(pts_xy) < min_pts:
            return []
        xy = pts_xy[:, :2]
        visited = np.zeros(len(pts_xy), dtype=bool)
        clusters: list[np.ndarray] = []

        if cKDTree is not None:
            nbrs_list = cKDTree(xy).query_ball_point(xy, r=self._eps)
            for i in range(len(pts_xy)):
                if visited[i]:
                    continue
                nbrs = nbrs_list[i]
                if len(nbrs) < min_pts:
                    visited[i] = True
                    continue

                cluster_idx: set[int] = set(nbrs)
                queue = list(nbrs)
                while queue:
                    j = queue.pop()
                    if visited[j]:
                        continue
                    visited[j] = True
                    new_nbrs = nbrs_list[j]
                    if len(new_nbrs) >= min_pts:
                        for nb in new_nbrs:
                            if nb not in cluster_idx:
                                cluster_idx.add(nb)
                                queue.append(nb)

                clusters.append(pts_xy[list(cluster_idx)])
            return clusters

        for i in range(len(pts_xy)):
            if visited[i]:
                continue

            dists = np.linalg.norm(xy - xy[i], axis=1)
            nbrs = np.where(dists < self._eps)[0]
            if len(nbrs) < min_pts:
                visited[i] = True
                continue

            cluster_idx_fb: set[int] = set(nbrs.tolist())
            queue = list(nbrs)
            while queue:
                j = queue.pop()
                if visited[j]:
                    continue
                visited[j] = True
                d2 = np.linalg.norm(xy - xy[j], axis=1)
                new_nbrs = np.where(d2 < self._eps)[0]
                if len(new_nbrs) >= min_pts:
                    for nb in new_nbrs:
                        if nb not in cluster_idx_fb:
                            cluster_idx_fb.add(int(nb))
                            queue.append(int(nb))

            clusters.append(pts_xy[list(cluster_idx_fb)])

        return clusters

    def _unpack_xyz_views(self, msg: PointCloud2) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """PointCloud2 verisini sıfır-kopya (x, y, z) 1B numpy görünümlerine açar."""
        fmap = {f.name: int(f.offset) for f in msg.fields}
        if not all(k in fmap for k in ("x", "y", "z")):
            return None
        n = int(msg.width) * int(msg.height)
        if n == 0:
            return None
        point_step = int(msg.point_step)
        needed = n * point_step
        try:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
        except TypeError:
            buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        if buf.size < needed:
            return None
        ox, oy, oz = fmap["x"], fmap["y"], fmap["z"]
        is_big = bool(getattr(msg, "is_bigendian", False))
        host_endian_ok = (is_big == (sys.byteorder == "big"))
        if host_endian_ok and ox == 0 and oy == 4 and oz == 8 and point_step % 4 == 0:
            cols = point_step // 4
            arr = np.frombuffer(buf, dtype=np.float32, count=n * cols).reshape(n, cols)
            return arr[:, 0], arr[:, 1], arr[:, 2]
        f32 = ">f4" if is_big else "<f4"
        dtype = np.dtype({
            "names": ["x", "y", "z"],
            "formats": [f32, f32, f32],
            "offsets": [ox, oy, oz],
            "itemsize": point_step,
        })
        structured = np.frombuffer(buf, dtype=dtype, count=n)
        return structured["x"], structured["y"], structured["z"]

    def _unpack_xyz_filtered(self, msg: PointCloud2) -> np.ndarray | None:
        """Tek geçişte sıfır-kopya XYZ görünümünden koridor/direk kutusu içindeki noktaları çıkarır."""
        try:
            views = self._unpack_xyz_views(msg)
            if views is None:
                return None
            x, y, z = views
            y_lim = max(self._corridor_hw, self._pole_max_lat)
            z_lo = min(self._min_z, self._pole_min_z)
            keep = (
                (x > 0.3)
                & (x < self._max_dist)
                & (np.abs(y) < y_lim)
                & (z > z_lo)
                & np.isfinite(z)
            )
            idx = np.flatnonzero(keep)
            if idx.size == 0:
                return np.empty((0, 3), dtype=np.float32)
            pts = np.empty((idx.size, 3), dtype=np.float32)
            pts[:, 0] = x[idx]
            pts[:, 1] = y[idx]
            pts[:, 2] = z[idx]
            return pts
        except Exception as e:
            self.get_logger().error(f"PointCloud2 unpack: {e}")
            return None

    def _unpack_xyz(self, msg: PointCloud2) -> np.ndarray | None:
        """PointCloud2 → (N,3) float32 (sıfır-kopya görünümden geçerli tüm noktalar)."""
        try:
            views = self._unpack_xyz_views(msg)
            if views is None:
                return None
            x, y, z = views
            finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if bool(finite.all()):
                pts = np.empty((x.shape[0], 3), dtype=np.float32)
                pts[:, 0] = x
                pts[:, 1] = y
                pts[:, 2] = z
                return pts
            idx = np.flatnonzero(finite)
            if idx.size == 0:
                return np.empty((0, 3), dtype=np.float32)
            pts = np.empty((idx.size, 3), dtype=np.float32)
            pts[:, 0] = x[idx]
            pts[:, 1] = y[idx]
            pts[:, 2] = z[idx]
            return pts
        except Exception as e:
            self.get_logger().error(f"PointCloud2 unpack: {e}")
            return None


def main(args=None):
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    try:
        node = LidarObstacleNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
