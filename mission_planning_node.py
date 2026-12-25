#!/usr/bin/env python3
"""
mission_planning_node.py — mimarideki planning/mission_planning node'unun sim uyarlaması.

Mimari orijinalinden farklar (geri taşıma diff'ini küçük tutmak için başka şey değişmedi):
  - `heading_is_enu_yaw` parametresi eklendi: final_odom_node STANDART ENU yaw yayınlar
    (0°=Doğu, saat yönünün tersi); waypoint_manager ise PUSULA heading bekler
    (0°=Kuzey, saat yönü). True ise pusula = (90 − enu_deg) % 360 çevrimi uygulanır.
    Bu bir yansıma olduğu için heading_offset_deg ile telafi EDİLEMEZ.
  - sys.path bootstrap'i: node install lib/araba altından symlink çalıştığı için
    scripts/ dizini path'e eklenir (deos_algorithms finder'ı da oradan gelir).

Sim launch'ta ayrıca: require_go_signal:=False, topic'ler sim adlarına parametreyle
yönlendirilir (mission_file/centerlines_file = share/araba/missions/*.geojson).
"""

import math
import os
import sys
import time
import json
from typing import Optional

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR in sys.path:
    sys.path.remove(_DIR)
sys.path.insert(0, _DIR)

_ARABA_LIB_CANDIDATES = (
    os.path.join(_DIR, "ros2_ws", "install", "araba", "lib", "araba"),
    os.path.join(_DIR, "ros2_ws", "src", "araba", "scripts"),
)
_araba_lib = next((p for p in _ARABA_LIB_CANDIDATES if os.path.isdir(p)), "")
if not _araba_lib:
    try:
        from ament_index_python.packages import get_package_prefix
        _pkg_lib = os.path.join(get_package_prefix("araba"), "lib", "araba")
        if os.path.isdir(_pkg_lib):
            _araba_lib = _pkg_lib
    except Exception:
        pass
if not _araba_lib:
    for _rel in (
        "~/Simulasyon_denemeleri/Entegrasyon/simulation_architecture-1_yuv23/"
        "simulation_architecture-main-arch/src/araba/scripts",
        "~/Simulasyon_denemeleri/Entegrasyon/simulation_architecture-1/"
        "simulation_architecture-main-arch/src/araba/scripts",
    ):
        _cand = os.path.expanduser(_rel)
        if os.path.isdir(_cand):
            _araba_lib = _cand
            break
if _araba_lib and os.path.isdir(_araba_lib) and _araba_lib not in sys.path:
    sys.path.append(_araba_lib)

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, NavSatFix
from std_msgs.msg import Bool, Float32, String

from deos_algorithms.geojson_mission_reader import GeoJsonMissionReader  # type: ignore[import-not-found]
from deos_algorithms.mission_manager import MissionManager  # type: ignore[import-not-found]
from deos_algorithms.route_graph import (  # type: ignore[import-not-found]
    build_graph_from_centerlines_geojson,
    edge_is_tunnel,
    load_centerlines_geojson,
    nearest_node_id,
)
from deos_algorithms.ros_topic_layout import build_deos_topics  # type: ignore[import-not-found]
from deos_algorithms.route_planner import (  # type: ignore[import-not-found]
    advance_mission_index_by_position,
    route_remaining_mission_via_graph,
    route_mission_plan_via_graph,
    route_mission_plan_without_graph,
)
from deos_algorithms.waypoint_manager import GpsPosition  # type: ignore[import-not-found]
from geo_utils import (
    BASE_TO_CENTER_Y,
    base_to_center_xy,
    ll_to_enu_m,
    wgs84_meters_per_deg,
)


GPS_TIMEOUT_SLOW_S = 2.0
GPS_TIMEOUT_STOP_S = 5.0
SPEED_DECAY_PER_SEC = 0.2
# Hıza-orantılı kontrol: araç bu kadar yol aldıysa kontrolü odom pozuyla yeniden
# koştur (ZAMAN değil KONUM çözünürlüğü sabit -> hız arttıkça güncelleme sıklaşır).
# 0.25 m: 2 m/s'de ~8 Hz, 4 m/s'de ~16 Hz. GPS tek başına ~0.9 Hz idi (geç dönüş).
CONTROL_STEP_M = 0.25
TURN_RULE_APPLY_DISTANCE_M = 8.0
# Kısıt uygulanan kavşaktan bu kadar uzaklaşınca "geçildi" sayarız ve perception'a
# temizleme sinyali yollarız; yoksa kısıt yapışkan kalıp sonraki kavşakları da bloklar.
INTERSECTION_PASSED_HYST_M = 4.0
TURN_PERM_CLEAR_GRACE_S = 1.0  # geçiş sonrası bayat turn_permissions'ı yok sayma süresi (duvar saati)
# Kısıt ilk görüldükten sonra hiçbir kavşağa bağlanamadan bu kadar yol alınırsa bayat say ve temizle
TURN_PERM_MAX_TRAVEL_M = 20.0

# Kavşak dönüş önceliği (/planning/turn_active): rotanın sıradaki bacağı belirgin bir
# yön değişimi istiyorsa vehicle_controller şerit görünse bile PLAN referansını sürer.
TURN_MIN_ANGLE_DEG = 35.0        # bacaklar arası açı eşiği: üstü "dönüş noktası"
# Keskin virajlar (L-köşe, >= 60°): tek çıkışlı olsa bile LANE şeridi düz görüp
# virajdan taşırabiliyor -> TURN önceliği zorunlu. Yumuşak virajlar (35..60°) LANE kalır.
TURN_FORCE_PRIORITY_DEG = 60.0
TURN_ENGAGE_DISTANCE_M = 10.0    # dönüş noktasına bu mesafede öncelik başlar
# Köşe ancak önceki waypoint geçilince "current" oluyor, yani dönüşü ~6 m kala fark
# ediyoruz. Geç fark edilen (yakın) dönüşlerde direksiyonu yakınlıkla orantılı güçlendir.
# Yalnız kavşak dönüşü için; viraj (şerit takibi) ve halka bunun dışında.
TURN_ENGAGE_REF = 10.0           # bu mesafede kazanç 1.0
TURN_LATE_MAX_GAIN = 1.8         # kazanç tavanı
# Dönüş çıkış eşiği yöne göre ayrı: sağ dönüşü erken bitirmek gerekiyor (tünel girişinde
# uzun süren kırış duvara sürtüyor), ama aynı erken bitirmeyi sola uygularsak 90°'lik sol
# dönüş yarıda kalıyor. Sağda erken bırak, solda yayın sonuna kadar dön.
TURN_EXIT_ALIGN_DEG = 35.0       # SOL (ve varsayılan): 10 -> 35° (tekerlek sönümü yüzünden 90°'yi aşıp sola taşmasın)
TURN_EXIT_ALIGN_DEG_RIGHT = 35.0 # SAĞ: 62° erken bırakıp sol şeride taşıyordu, 28°+R=3.4 sağa yakındı -> 35° orta nokta

# Kavşak dönüş yayı: köşe waypoint'ine kilitlenmek yerine giriş/çıkış bacaklarına teğet
# bir daire yayı çizip onu izliyoruz. Köşeye nişan almak, hedef tam önde olduğundan köşe
# üstüne binene kadar sıfır direksiyon üretiyor, sonra ani tam kilitle şerit dışına taşıyordu.
TURN_ARC_RADIUS_M = 4.0          # yay yarıçapı (min dönüş yarıçapı ~2.9 m + takip marjı)
TURN_ARC_LOOKAHEAD_M = 2.5       # yay üzerinde nişan alınan ileri nokta
TURN_ARC_PRE_M = 12.0            # yay öncesi düz koşu (yaklaşırken projeksiyon için)
TURN_ARC_POST_M = 8.0            # yay sonrası düz koşu (çıkışta lookahead için)
# Sağ dönüşte yay, çıkış teğetine bu kadar kala bırakılır: son metrelerde direksiyon
# zaten açılıyor, kalan hizalanmayı şerit takibi toparlar. Solda 0 (yay sonuna kadar dön).
TURN_ARC_RELEASE_LEAD_M = 0.0        # SOL / varsayılan
TURN_ARC_RELEASE_LEAD_RIGHT_M = 0.0  # SAĞ: 3.0 -> 0.0 (erken bırakıp ters şeride taşma)
TURN_ARC_POST_MAX_HOLD_M = 6.0       # Çıkış uzantısı sonu emniyeti (hiza sağlanmasa da bırak)

# Döner kavşak izinin yarıçapı. Haritanın merkez çizgisi düğümleri halkanın iç kenarına
# (r≈6.5-7.1 m) yapışık; araç yarı genişliği 0.8 m olunca iç tekerlek orta adaya ~0.4 m
# kalıyor ve dönüşte biraz kesince adaya çıkıyor. Sürülebilir bant 5.3-10.7 m; izi bandın
# ortasına (8 m) kaydırınca iki yana da ~2.7 m pay kalıyor.
RB_LANE_RADIUS_M = 8.0
# Döner kavşak Pure Pursuit bakış mesafesi: 2.5 m kavşak yayında iyi ama uzun düz
# girişli döner kavşakta +1.00 -> -0.64 -> +1.00 S-salınımı yapıyordu; 4.2 m yumuşatır.
RB_LOOKAHEAD_M = 4.2
# Köşe kesme sınırı: yay apeksi köşe düğümünün en fazla bu kadar içinden geçsin (şerit
# yarı genişliği 1.45 - araç yarısı ~0.65 - pay). Aşarsa yay açıortay boyunca dışa kaydırılır;
# bu kayma giriş/çıkış hattını yandan en fazla TURN_ARC_MAX_OUT_SWING_M öteler (dıştan al,
# içten çık).
TURN_ARC_MAX_INNER_CUT_M = 0.7
TURN_ARC_MAX_OUT_SWING_M = 0.20  # 0.65 -> 0.20: karşı şeride geniş açılmadan hafif giriş payı
WHEELBASE_M = 1.675              # araç dingil mesafesi (URDF)
MAX_STEER_RAD = 0.5236           # tam kilit tekerlek açısı (vehicle_controller ile aynı)

# Durak cebi manevrası. Cepler durak levhasından hemen sonra hep SAĞA kıvrılan çizili
# (fiziksel değil) ceplerdir: araç sağa yanaşır, kısa süre bekler, geri şeride çıkar.
# Yön-tabanlı bir S manevrası (giriş: sağa kır, düzel; bekle; çıkış: sola kır, düzel).
# Zamanlama yerine yön farkı eşiklerine bakıldığından RTF'ten bağımsız çalışır.
# maneuver_active + steering_ref + speed_limit ile vehicle_controller MANEUVER modunu sürer.
DURAK_TURN_DEG = 42.0            # girişte girilen yön farkı (cebin yanal derinliği)
DURAK_ALIGN_TOL_DEG = 6.0       # "düzeldi" toleransı (giriş yönüne dönüş)
# Çıkışta araç sola bu kadar dönünce (burnu şeride kırılınca) manevra bırakılır;
# son hizalanmayı şerit takibi yapar. Simetrik S'in "sağa kırıp düzel" fazı aracı
# sağa savurup şeritten çıkarıyordu — o faz kaldırıldı.
DURAK_EXIT_TURN_DEG = 22.0
DURAK_STEER = 0.72             # manevra direksiyon oranı (+ = SAĞA)
DURAK_CRAWL_RATIO = 0.35       # manevra sürünme hız oranı (0..1)
DURAK_HOLD_S = 3.0             # cepte bekleme (duvar saati; izleyicinin gördüğü süre)
# Manevra, durak levhasının (waypoint) EN YAKIN geçildiği andan bu kadar sonra başlar.
# arrival_radius (3 m) manevrayı levhadan önce tetikliyordu; levhayı ~1.5 m geçtikten
# sonra cebe girsin diye en yakın yaklaşım mesafesine göre kapı. Varış yarıçapından ve
# şeridin levhaya yanal uzaklığından bağımsızdır.
DURAK_PAST_M = 1.5
# Durak cebi manevrası (~10-12 m) tamamlandığında aracın arkasında kalmış yakın ara
# rota noktalarını (checkpoint) otomatik atlama sınırları (görev noktaları asla atlanmaz).
DURAK_POST_SKIP_MAX_M = 15.0
DURAK_POST_SKIP_BEHIND_DEG = 95.0

# Rotadan sapma bekçisi: aktif hedefe mesafe, o hedef için görülen minimumdan bu kadar
# artarsa dönüş kaçırılmış demektir -> mevcut konumdan rota yeniden planlanır.
OFF_ROUTE_MARGIN_M = 10.0
OFF_ROUTE_REPLAN_COOLDOWN_S = 5.0

# Rota yeniden hesaplanırken dönüş yok. "Sola dönülemez" gibi bir kısıt görülünce rota
# baştan planlanır; bu sürede (özellikle kısıt altında rota bulunamayıp eski plan
# korunurken) eski plan hâlâ yasak dönüşü gösterir. O yüzden replan başlar başlamaz dönüş
# önceliğini bırakıp kontrolü şerit takibine veriyoruz; rota oturunca dönüşler geri açılır.
ROUTE_UNSTABLE_HOLD_S = 2.0      # replan denemesinden sonra dönüşün bastırıldığı süre
NO_ROUTE_COOLDOWN_S = 2.0        # rota bulunamazsa bu süre boyunca tekrar deneme (fırtına önleme)


def _param_as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "on")
    return bool(v)


def _angle_diff_deg(a: float, b: float) -> float:
    """Return signed smallest difference a-b in degrees in [-180, 180]."""
    d = (float(a) - float(b) + 180.0) % 360.0 - 180.0
    return d


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Forward azimuth (deg) from (lat1,lon1) to (lat2,lon2)."""
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    dl = math.radians(float(lon2) - float(lon1))
    y = math.sin(dl) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

class MissionPlanningNode(Node):
    def __init__(self):
        super().__init__("mission_planning_node")

        self.declare_parameter("deos_root", "/deos")
        _T = build_deos_topics(str(self.get_parameter("deos_root").value))

        self.declare_parameter("mission_file", "")
        self.declare_parameter("centerlines_file", "")
        self.declare_parameter("centerlines_round_decimals", 7)
        # Centerlines'ta tunnel: true varsa rota en az bir tünel kenarından geçer (görev GeoJSON gerekmez).
        self.declare_parameter("tunnel_mandatory", True)
        self.declare_parameter("mission_only_reorder_by_nearest", True)
        self.declare_parameter("mission_only_keep_park_last", True)
        # UMS-2 Go: araç göreve başlamadan önce onay bekle
        self.declare_parameter("require_go_signal", True)
        self.declare_parameter("go_topic", _T["hardware_motion_enable"])
        self.declare_parameter("heading_offset_deg", 0.0)
        # SİM UYARLAMASI: heading kaynağı ENU yaw yayınlıyorsa (final_odom_node) pusulaya çevir.
        self.declare_parameter("heading_is_enu_yaw", False)
        # Ek mimari uyumu: heading kaynağı opsiyonel olarak final_odom'dan alınabilir
        self.declare_parameter("heading_source", "final_odom")  # "final_odom" tercih (KISS-ICP+EKF); "imu" sadece odometri yoksa
        self.declare_parameter("final_odom_topic", _T["localization_odom_final"])
        # Datum: final_odom'un ENU pozunu lat/lon'a geri çevirmek için (dönüş kontrolü)
        self.declare_parameter("datum_lat", 40.7899)
        self.declare_parameter("datum_lon", 29.5089)
        self.declare_parameter("base_to_center_y", BASE_TO_CENTER_Y)
        self.declare_parameter("gps_fix_topic", _T["sensors_gps_fix"])
        self.declare_parameter("imu_topic", _T["sensors_imu"])
        self.declare_parameter("perception_turn_permissions_topic", _T["perception_fusion_turn_permissions"])
        self.declare_parameter("perception_decision_debug_topic", _T["perception_fusion_decision_debug"])
        self.declare_parameter("perception_park_complete_topic", _T["perception_fusion_park_complete"])
        self.declare_parameter("planning_steering_topic", _T["planning_steering_ref"])
        self.declare_parameter("planning_speed_topic", _T["planning_speed_limit"])
        self.declare_parameter("planning_current_task_topic", _T["planning_current_task"])
        self.declare_parameter("planning_arrived_topic", _T["planning_arrived"])
        self.declare_parameter("planning_park_mode_topic", _T["planning_park_mode"])
        self.declare_parameter("planning_park_remaining_topic", _T["planning_park_remaining_s"])
        # SİM EKİ (5. adım): kavşak dönüş önceliği sinyali (ros_topic_layout'ta yok)
        self.declare_parameter("planning_turn_active_topic", "/planning/turn_active")
        # SİM EKİ: kısıtın bağlandığı kavşak geçildi → perception tabela kısıtlarını temizlesin
        self.declare_parameter("planning_intersection_passed_topic", "/planning/intersection_passed")
        self.declare_parameter("planning_maneuver_active_topic", "/planning/maneuver_active")
        self.declare_parameter("park_timeout_s", 180.0)
        self.declare_parameter("park_require_complete_signal", True)

        mission_file = str(self.get_parameter("mission_file").value)
        centerlines_file = str(self.get_parameter("centerlines_file").value)
        centerlines_round = int(self.get_parameter("centerlines_round_decimals").value)
        self._tunnel_mandatory = _param_as_bool(self.get_parameter("tunnel_mandatory").value)
        self._park_timeout_s = float(self.get_parameter("park_timeout_s").value)
        self._park_require_complete = _param_as_bool(self.get_parameter("park_require_complete_signal").value)
        self._mission_only_reorder = _param_as_bool(self.get_parameter("mission_only_reorder_by_nearest").value)
        self._mission_only_keep_park_last = _param_as_bool(self.get_parameter("mission_only_keep_park_last").value)
        self._heading_offset = float(self.get_parameter("heading_offset_deg").value)
        self._heading_is_enu = _param_as_bool(self.get_parameter("heading_is_enu_yaw").value)
        self._heading_source = str(self.get_parameter("heading_source").value).strip().lower()
        self._require_go = _param_as_bool(self.get_parameter("require_go_signal").value)
        self._go_ok: bool = False
        self._go_stamp: float = 0.0

        self._manager: MissionManager | None = None
        self._base_plan = None
        if mission_file:
            reader = GeoJsonMissionReader()
            self._base_plan = reader.read_file(mission_file)
        else:
            self.get_logger().warn("mission_file parametresi boş — waypoint takibi pasif")

        # Yol graph'ı (lane centerlines) — node/edge'ler açılışta otomatik çıkarılır.
        self._route_graph = None
        self._graph_by_id: dict[int, object] = {}
        self._junction_cache: dict[tuple[float, float], bool] = {}
        if centerlines_file:
            try:
                gj = load_centerlines_geojson(centerlines_file)
                self._route_graph = build_graph_from_centerlines_geojson(gj, coord_round_decimals=centerlines_round)
                self._graph_by_id = {n.id: n for n in self._route_graph.nodes}
                n_nodes = len(self._route_graph.nodes)
                n_edges = sum(len(v) for v in self._route_graph.adj.values())
                self.get_logger().info(
                    f"Centerlines yüklendi: nodes={n_nodes} edges={n_edges} — {centerlines_file}"
                )
            except Exception as e:
                self.get_logger().error(f"Centerlines yüklenemedi: {centerlines_file} — {e}")

        # Döner kavşak düğümleri (centerlines props tur='kavsak'): halka üzerindeki
        # plan noktaları kavşak-dönüşü mekanizmasıyla (plan önceliği + pure pursuit)
        # izlenir — bacak açısı eşiği halkanın yumuşak kıvrımını yakalayamaz, yoksa araç
        # halkada düz devam ediyor.
        self._rb_keys: set[tuple[float, float]] = set()
        self._rb_center_ll: tuple[float, float] | None = None
        self._rb_node_radius_m: float = 0.0
        if self._route_graph is not None:
            by_id = self._graph_by_id
            for _edges in self._route_graph.adj.values():
                for _e in _edges:
                    if str((_e.props or {}).get("tur", "")) == "kavsak":
                        for _nid in (int(_e.u), int(_e.v)):
                            _n = by_id.get(_nid)
                            if _n is not None:
                                self._rb_keys.add((round(float(_n.lat), 7), round(float(_n.lon), 7)))
            if self._rb_keys:
                # Halkanın MERKEZİ (tam daire olduğu için düğümlerin ağırlık merkezi)
                # ve ortalama yarıçapı — iz dışarı kaydırılırken kullanılır (bkz.
                # RB_LANE_RADIUS_M ve _begin_roundabout).
                _lats = [k[0] for k in self._rb_keys]
                _lons = [k[1] for k in self._rb_keys]
                self._rb_center_ll = (sum(_lats) / len(_lats), sum(_lons) / len(_lons))
                _rs = [math.hypot(*self._ll_to_enu_m(la, lo, *self._rb_center_ll))
                       for la, lo in self._rb_keys]
                self._rb_node_radius_m = sum(_rs) / len(_rs)
                self.get_logger().info(
                    f"Döner kavşak: {len(self._rb_keys)} düğüm, merkez çizgisi yarıçapı "
                    f"{self._rb_node_radius_m:.1f} m -> iz {RB_LANE_RADIUS_M:.1f} m'ye "
                    f"kaydırılacak (sürülebilir halka 5.3-10.7 m, ortası 8.0)")

        # Routing: Mission noktalarını graph'a snap edip Dijkstra ile bir route waypoint listesi üret.
        self._tunnel_edges: set[tuple[int, int]] = set()
        self._tunnel_nodes: set[int] = set()
        if self._route_graph is not None:
            for _edges in self._route_graph.adj.values():
                for _e in _edges:
                    if edge_is_tunnel(_e):
                        self._tunnel_edges.add((int(_e.u), int(_e.v)))
                        self._tunnel_nodes.add(int(_e.u))
                        self._tunnel_nodes.add(int(_e.v))
        self._tunnel_entered: bool = False
        self._tunnel_passed: bool = False
        self._prev_graph_node: int | None = None
        self._blocked_edges: set[tuple[int, int]] = set()
        self._road_blocked: bool = False
        self._road_blocked_streak: int = 0  # debounce: tek karelik sahte road_blocked replan tetiklemesin
        self._entry_blocked: bool = False
        self._entry_replanned_node: Optional[int] = None
        self._mission_idx: int = 0  # base_plan hedef indeksi (replan için)
        self._last_turn_replan_sig: str = ""
        self._last_turn_replan_t: float = 0.0
        # Rota oturmamışken (replan sürerken/rota bulunamazken) dönüş bastırılır
        self._route_unstable_until: float = 0.0
        self._no_route_until: float = 0.0
        self._route_unstable_logged: bool = False
        # Kavşak dönüş durumu (vehicle_controller'a PLAN önceliği sinyali)
        self._turn_active: bool = False
        self._turn_is_roundabout: bool = False
        self._turn_rb_exit_idx: int | None = None
        self._turn_wp_index: int | None = None
        self._turn_path: list | None = None            # dönüş yayı ENU noktaları (köşe=origin)
        self._turn_path_segs: tuple[list, float] | None = None  # önceden hesaplanmış segmentler + toplam yol
        self._turn_path_origin: tuple | None = None    # yay ENU çerçevesinin (lat, lon) orijini
        self._turn_arc_s_exit: float = 0.0             # yay bitiş (T2) kümülatif mesafesi
        self._turn_arc_s_here: float = 0.0             # aracın yay üzerindeki son ilerlemesi
        self._turn_engage_dist: float | None = None    # dönüş tetiklendiğindeki wp mesafesi
        self._turn_is_right: bool = False              # dönüş yönü: sağ mı? (çıkış eşiği yöne göre)
        # Viraj (kavşak değil): yay yine kurulur ama vehicle_controller'a turn_active=False
        # yayınlanır -> LANE önceliği korunur; yay yalnızca şerit DÜŞÜNCE PLAN'ın steering_ref'i
        # olarak virajı takip eder (waypoint'e düz nişan alıp virajı KESMESİN).
        self._turn_suppress_priority: bool = False
        self._curve_skip_logged_idx: int = -1  # viraj logu wp başına bir kez
        self._plan_points: list = []  # aktif planın noktaları (dönüş geometrisi için)
        # Rotadan sapma bekçisi durumu
        self._min_dist_to_wp: float = float("inf")
        self._min_dist_wp_idx: int = -1
        self._last_offroute_replan_t: float = 0.0

        if self._base_plan is not None:
            plan = self._base_plan
            if self._route_graph is not None:
                try:
                    plan = route_mission_plan_via_graph(
                        self._base_plan,
                        self._route_graph,
                        tunnel_mandatory=self._tunnel_mandatory,
                    )
                    self.get_logger().info(
                        f"Routing aktif: {len(self._base_plan)} hedef -> {len(plan)} route waypoint"
                    )
                except Exception as e:
                    self.get_logger().error(f"Routing başarısız, mission plan kullanılacak — {e}")
                    plan = self._base_plan
            else:
                plan = route_mission_plan_without_graph(
                    self._base_plan,
                    reorder_checkpoints_by_nearest=self._mission_only_reorder,
                    keep_park_last=self._mission_only_keep_park_last,
                )
                self.get_logger().info(
                    f"Mission-only routing aktif: {len(self._base_plan)} hedef -> {len(plan)} waypoint"
                )
            self._manager = self._make_manager(plan)
            self._plan_points = list(plan.points)  # dönüş tespiti için rota geometrisi
            self.get_logger().info(f"Görev yüklendi: {len(plan)} waypoint — {mission_file}")

        self._heading_deg = 0.0
        self._gps_stamp: float = -float("inf")
        self._final_odom_stamp: float = -float("inf")
        # Dönüş kontrolü için konum ve heading aynı kaynaktan gelmeli. Konum GPS'ten
        # (~0.9 Hz), heading odom'dan (~50 Hz) alınırsa araç dönerken heading döner ama
        # konum donuk kalır; pure-pursuit bearing hatası salınır ve dönüş çok uzar.
        self._datum_lat_deg = float(self.get_parameter("datum_lat").value)
        self._datum_lon_deg = float(self.get_parameter("datum_lon").value)
        self._base_to_center_y = float(self.get_parameter("base_to_center_y").value)
        self._m_per_deg_lat, self._m_per_deg_lon = wgs84_meters_per_deg(self._datum_lat_deg)
        self._odom_lat: float | None = None
        self._odom_lon: float | None = None
        self._last_turn_dist_m: float = 999.0   # son wp mesafesi (odom taze direksiyon için)
        self._last_ctrl_xy: tuple[float, float] | None = None  # son kontrol pozu (mesafe kapısı)

        self._last_steering = 0.0
        self._last_speed = 0.0
        self._last_task = ""
        # _tick_timeout'un yeniden yayınlaması için son yayın değerleri (_publish doldurur)
        self._last_arrived = False
        self._last_park_mode = False
        self._last_park_remaining = 0.0
        self._turn_perm: dict | None = None
        # Bir dönüş-kısıtı (tabela) için replan bir kez BAŞARILI olunca o rotayı kilitle:
        # aynı kısıt görünürken tekrar tekrar replan yapıp rotayı değiştirmesin (rota her
        # ilerlemede yeniden kurulup route_unstable ile dönüşü öldürüyordu). Sadece kısıt
        # DEĞİŞİRSE (yeni/başka tabela) yeni replan. Kısıt kalkınca sıfırlanır.
        self._replanned_restr_sig: tuple | None = None
        self._replanned_restr_node: int | None = None
        # Durak cebi manevrası durumu (bkz. _durak_step)
        self._maneuver_active = False
        self._durak_phase = "idle"        # idle | giris | duzel_in | bekle | cikis | duzel_out
        self._durak_entry_heading = 0.0
        self._durak_hold_until = -float("inf")
        self._durak_engaged = False       # bu durak için manevra penceresine girildi mi
        self._durak_min_wp_d = float("inf")  # levhaya (waypoint) görülen en yakın mesafe
        # Dönüş kısıtı kavşak-kapsamı durumu (bkz. _track_restriction_junction)
        self._restr_junction: tuple[float, float] | None = None
        self._restr_junction_min_d: float = float("inf")
        self._turn_perm_ignore_until: float = -float("inf")
        self._turn_perm_origin: tuple[float, float] | None = None
        self._turn_perm_origin_sig: tuple | None = None

        self.create_subscription(NavSatFix, str(self.get_parameter("gps_fix_topic").value), self._gps_cb, qos_profile_sensor_data)
        if self._heading_source == "imu":
            self.create_subscription(Imu, str(self.get_parameter("imu_topic").value), self._imu_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, str(self.get_parameter("final_odom_topic").value), self._final_odom_cb, qos_profile_sensor_data)
        self.create_subscription(
            String, str(self.get_parameter("perception_turn_permissions_topic").value), self._turn_perm_cb, 10
        )
        self.create_subscription(
            String, str(self.get_parameter("perception_decision_debug_topic").value), self._decision_debug_cb, 10
        )
        self.create_subscription(Bool, str(self.get_parameter("go_topic").value), self._go_cb, 10)

        self._pub_steer = self.create_publisher(Float32, str(self.get_parameter("planning_steering_topic").value), 10)
        self._pub_speed = self.create_publisher(Float32, str(self.get_parameter("planning_speed_topic").value), 10)
        self._pub_task = self.create_publisher(String, str(self.get_parameter("planning_current_task_topic").value), 10)
        self._pub_arrived = self.create_publisher(Bool, str(self.get_parameter("planning_arrived_topic").value), 10)
        self._pub_park_mode = self.create_publisher(Bool, str(self.get_parameter("planning_park_mode_topic").value), 10)
        self._pub_park_remaining = self.create_publisher(
            Float32, str(self.get_parameter("planning_park_remaining_topic").value), 10
        )
        self._pub_turn_active = self.create_publisher(
            Bool, str(self.get_parameter("planning_turn_active_topic").value), 10
        )
        self._pub_intersection_passed = self.create_publisher(
            Bool, str(self.get_parameter("planning_intersection_passed_topic").value), 10
        )
        self._pub_maneuver = self.create_publisher(
            Bool, str(self.get_parameter("planning_maneuver_active_topic").value), 10
        )

        # Park tamamlandı sinyali (perception) — park girişinden sonra 3dk içinde park etmek için
        self.create_subscription(
            Bool, str(self.get_parameter("perception_park_complete_topic").value), self._park_complete_cb, 10
        )

        self.create_timer(0.2, self._tick_timeout)  # 5 Hz

    def _make_manager(self, plan) -> MissionManager:
        return MissionManager(
            plan,
            park_timeout_s=getattr(self, "_park_timeout_s", 180.0),
            park_require_complete_signal=getattr(self, "_park_require_complete", True),
        )

    def _effective_tunnel_mandatory(self) -> bool:
        return bool(self._tunnel_mandatory and not getattr(self, "_tunnel_passed", False))

    def _update_tunnel_progress(self, lat: float, lon: float, *, cur_node: int | None = None) -> None:
        if self._route_graph is None or not getattr(self, "_tunnel_edges", None):
            return
        if cur_node is None:
            try:
                cur_node = int(nearest_node_id(self._route_graph, lat=float(lat), lon=float(lon)))
            except Exception:
                return
        if self._prev_graph_node is not None and (self._prev_graph_node, cur_node) in self._tunnel_edges:
            self._tunnel_entered = True
        if cur_node in self._tunnel_nodes:
            self._tunnel_entered = True
        elif self._tunnel_entered:
            self._tunnel_passed = True
        self._prev_graph_node = cur_node

    def _turn_blocked_edges(self, *, cur_node: int, heading_deg: float) -> set[tuple[int, int]]:
        """
        Turn permissions -> temporarily blocked directed edges out of `cur_node`.
        Lightweight approximation: classify outgoing edges as left/straight/right
        by comparing edge bearing to current heading.
        """
        if self._turn_perm is None or self._route_graph is None:
            return set()

        forced = self._turn_perm.get("forced_direction")
        left_ok = bool(self._turn_perm.get("left", True))
        straight_ok = bool(self._turn_perm.get("straight", True))
        right_ok = bool(self._turn_perm.get("right", True))

        # Treat pass_left/pass_right/roundabout as non-forced for global routing
        if forced in {"pass_left", "pass_right", "roundabout", None}:
            forced = None

        by_id = getattr(self, "_graph_by_id", None)
        if not by_id:
            by_id = {n.id: n for n in self._route_graph.nodes}
        n0 = by_id.get(int(cur_node))
        if n0 is None:
            return set()

        edges = self._route_graph.adj.get(int(cur_node), [])
        if len(edges) <= 1:
            return set()

        blocked: set[tuple[int, int]] = set()
        straight_thr = 25.0
        side_thr = 25.0

        for e in edges:
            n1 = by_id.get(int(e.v))
            if n1 is None:
                continue
            b = _bearing_deg(n0.lat, n0.lon, n1.lat, n1.lon)
            rel = _angle_diff_deg(b, float(heading_deg))  # + => right, - => left

            is_left = rel <= -side_thr
            is_right = rel >= side_thr
            is_straight = abs(rel) < straight_thr

            if forced == "left":
                if not is_left:
                    blocked.add((int(e.u), int(e.v)))
                continue
            if forced == "right":
                if not is_right:
                    blocked.add((int(e.u), int(e.v)))
                continue
            if forced == "straight":
                if not is_straight:
                    blocked.add((int(e.u), int(e.v)))
                continue

            if (not left_ok) and is_left:
                blocked.add((int(e.u), int(e.v)))
            if (not right_ok) and is_right:
                blocked.add((int(e.u), int(e.v)))
            if (not straight_ok) and is_straight:
                blocked.add((int(e.u), int(e.v)))

        if len(blocked) >= len(edges):
            return set()
        return blocked

    def _now_s(self) -> float:
        if getattr(self, "_clock", None) is not None:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _go_cb(self, msg: Bool) -> None:
        self._go_ok = bool(msg.data)
        self._go_stamp = self._now_s()

    def _park_complete_cb(self, msg: Bool) -> None:
        if self._manager is None:
            return
        if bool(msg.data):
            self._manager.notify_park_completed()

    def _turn_perm_cb(self, msg: String) -> None:
        try:
            perm = json.loads(msg.data) if msg.data else None
        except Exception:
            perm = None
        # Kavşak yeni geçildi: perception'ın temizliği yetişene dek bayat kısıtları yok say
        if (
            perm is not None
            and self._perm_is_restrictive(perm)
            and self._now_s() < self._turn_perm_ignore_until
        ):
            perm = None
        self._turn_perm = perm

    @staticmethod
    def _perm_is_restrictive(perm: dict) -> bool:
        """turn_permissions rota/dönüş kısıtı içeriyor mu? (pass_left/right ve
        roundabout geçici manevra ipuçlarıdır, rota kısıtı sayılmaz)."""
        if perm.get("forced_direction") in {"left", "right", "straight"}:
            return True
        return not (
            bool(perm.get("left", True))
            and bool(perm.get("straight", True))
            and bool(perm.get("right", True))
        )

    def _clear_turn_restriction(self, reason: str) -> None:
        """Aktif tabela dönüş kısıtını temizle ve perception'a kavşak-geçildi bildir."""
        self._pub_intersection_passed.publish(Bool(data=True))
        self._turn_perm = None
        self._turn_perm_ignore_until = self._now_s() + TURN_PERM_CLEAR_GRACE_S
        self._restr_junction = None
        self._restr_junction_min_d = float("inf")
        self._turn_perm_origin = None
        self._turn_perm_origin_sig = None
        self._replanned_restr_sig = None
        self._replanned_restr_node = None
        self.get_logger().warn(f"KAVŞAK GEÇİLDİ: tabela dönüş kısıtları temizlendi ({reason})")

    def _find_restriction_junction(self, pos, wp_state) -> tuple[float, float, float] | None:
        """
        Aktif dönüş kısıtının bağlanacağı kavşak koordinatını bul -> (lat, lon, dist_m).
        Önce current_wp kontrol edilir; durak (STOP) veya ara nokta üzerindeyken
        yakındaki kavşağın kaçırılmaması için önümüzdeki plan noktaları da taranır.
        """
        cur = wp_state.current_wp
        if cur is not None:
            d_cur = float(wp_state.distance_to_wp_m)
            if d_cur <= TURN_RULE_APPLY_DISTANCE_M and self._is_junction(cur):
                return (float(cur.lat), float(cur.lon), d_cur)

        plan_pts = getattr(self, "_plan_points", None)
        wp_idx = getattr(wp_state, "wp_index", None)
        if plan_pts and wp_idx is not None:
            best = None
            start_i = max(0, int(wp_idx))
            end_i = min(len(plan_pts), start_i + 5)
            for cand in plan_pts[start_i:end_i]:
                if not self._is_junction(cand):
                    continue
                ex, ny = self._ll_to_enu_m(pos.lat, pos.lon, float(cand.lat), float(cand.lon))
                d = math.hypot(ex, ny)
                if d <= TURN_RULE_APPLY_DISTANCE_M and (best is None or d < best[2]):
                    best = (float(cand.lat), float(cand.lon), d)
            if best is not None:
                return best
        return None

    def _track_restriction_junction(self, pos, wp_state) -> None:
        """
        Aktif dönüş kısıtını, uygulandığı KAVŞAK waypoint'ine bağlar; araç o
        kavşaktan INTERSECTION_PASSED_HYST_M uzaklaşınca perception'a
        intersection_passed yayınlar (traffic_sign_logic bekleyen kısıtları
        temizler). Kısıt koordinata bağlandığından waypoint ilerlese de takip sürer.
        """
        if self._turn_perm is None or not self._perm_is_restrictive(self._turn_perm):
            if self._restr_junction is None:
                self._turn_perm_origin = None
                self._turn_perm_origin_sig = None
            return

        if self._restr_junction is None:
            sig = self._restr_sig()
            origin = getattr(self, "_turn_perm_origin", None)
            origin_sig = getattr(self, "_turn_perm_origin_sig", None)
            if origin is None or origin_sig != sig:
                self._turn_perm_origin = (float(pos.lat), float(pos.lon))
                self._turn_perm_origin_sig = sig
                origin = self._turn_perm_origin

            hit = self._find_restriction_junction(pos, wp_state)
            if hit is not None:
                self._restr_junction = (hit[0], hit[1])
                self._restr_junction_min_d = float(hit[2])
                self.get_logger().info(
                    f"Dönüş kısıtı kavşağa bağlandı: ({self._restr_junction[0]:.7f}, {self._restr_junction[1]:.7f})"
                )
                return

            # Emniyet ağı: kısıt hiçbir kavşağa bağlanamadan uzun mesafe taşındıysa
            # bayat sayıp temizle (sonraki ilgisiz kavşakların dönüşünü zehirlemesin).
            ox, oy = self._ll_to_enu_m(pos.lat, pos.lon, origin[0], origin[1])
            if math.hypot(ox, oy) >= TURN_PERM_MAX_TRAVEL_M:
                self._clear_turn_restriction("max_travel_exceeded")
            return

        ex, ny = self._ll_to_enu_m(pos.lat, pos.lon, self._restr_junction[0], self._restr_junction[1])
        d = math.hypot(ex, ny)
        if d < self._restr_junction_min_d:
            self._restr_junction_min_d = d
            return
        if d >= self._restr_junction_min_d + INTERSECTION_PASSED_HYST_M:
            self._clear_turn_restriction("intersection_passed")

    def _decision_debug_cb(self, msg: String) -> None:
        # decision_debug JSON: {final: {...}, candidates: [...], entry_blocked: bool, ...}
        try:
            d = json.loads(msg.data) if msg.data else {}
            reasons = d.get("final", {}).get("reasons") or d.get("reasons") or []
            rb = any(str(r) == "road_blocked" for r in reasons)
            # Debounce: kalıcı kenar bloklaması pahalı bir karar — algıdan art arda
            # en az 3 mesaj (5 Hz'de ~0.6 s) road_blocked gelmeden tetikleme.
            self._road_blocked_streak = self._road_blocked_streak + 1 if rb else 0
            self._road_blocked = self._road_blocked_streak >= 3
            self._entry_blocked = bool(d.get("entry_blocked", False))
        except Exception:
            self._road_blocked = False
            self._road_blocked_streak = 0
            self._entry_blocked = False

    def _clear_turn_path(self) -> None:
        self._turn_path = None
        self._turn_path_segs = None
        self._turn_path_origin = None

    def _set_turn_path(self, pts: list[tuple[float, float]], origin: tuple[float, float]) -> None:
        self._turn_path = pts
        self._turn_path_origin = origin
        segs = []
        s_acc = 0.0
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            dx, dy = bx - ax, by - ay
            seg2 = dx * dx + dy * dy
            seg = math.sqrt(seg2)
            segs.append((ax, ay, dx, dy, seg, seg2, s_acc))
            s_acc += seg
        self._turn_path_segs = (segs, s_acc)

    def _reset_route_tracking(self) -> None:
        """Replan sonrası: waypoint indeksleri değişti, dönüş/sapma takibini sıfırla."""
        self._turn_active = False
        self._turn_suppress_priority = False
        self._turn_is_roundabout = False
        self._turn_rb_exit_idx = None
        self._turn_wp_index = None
        self._clear_turn_path()
        self._turn_arc_s_exit = 0.0
        self._turn_arc_s_here = 0.0
        self._min_dist_to_wp = float("inf")
        self._min_dist_wp_idx = -1

    def _is_junction(self, wp) -> bool:
        """
        Dönüş noktası gerçek bir KAVŞAK mı? Graph'ta düğümden 2+ çıkış varsa
        kavşaktır (düz gitme/dönme seçeneği var — ONNX'in düz şeridi TURN
        önceliğini gerektirir). Tek çıkışlı düğüm VİRAJDIR: yol zaten kıvrılır,
        şerit takibi virajı kendisi döner, TURN önceliği gereksiz ve zararlıdır.
        """
        if self._route_graph is None:
            return True  # graph yoksa ayrım yapılamaz: eski (her dönüşte) davranış
        key = (round(float(wp.lat), 7), round(float(wp.lon), 7))
        cache = getattr(self, "_junction_cache", None)
        if cache is not None and key in cache:
            return cache[key]
        try:
            nid = int(nearest_node_id(self._route_graph, lat=float(wp.lat), lon=float(wp.lon)))
            res = len(self._route_graph.adj.get(nid, [])) >= 2
        except Exception:
            return True
        if cache is not None:
            cache[key] = res
        return res

    @staticmethod
    def _ll_to_enu_m(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
        """(lat,lon) -> (E,N) metre, (lat0,lon0) orijinli WGS84 teğet düzlem."""
        return ll_to_enu_m(float(lat), float(lon), float(lat0), float(lon0))

    def _build_turn_arc(self, cur, nxt, leg_in_deg: float, turn_deg: float) -> None:
        """
        Giriş/çıkış bacaklarına teğet dairesel yay üretir: dönüş, köşe noktası yerine
        giriş->çıkış arasında tanımlı bir rota üzerinden takip edilir. Yay köşeden önce
        başladığından araç direksiyonu erken kırar ve şeritte kalır. Nokta listesi
        köşe-orijinli ENU'dur; başına/sonuna düz koşular eklenir.
        """
        lat0, lon0 = float(cur.lat), float(cur.lon)
        ex, ny = self._ll_to_enu_m(float(nxt.lat), float(nxt.lon), lat0, lon0)
        leg_out_len = math.hypot(ex, ny)
        if leg_out_len < 1.0:
            self._clear_turn_path()
            return
        b_in = math.radians(float(leg_in_deg))
        u_in = (math.sin(b_in), math.cos(b_in))          # pusula -> ENU birim vektör
        u_out = (ex / leg_out_len, ny / leg_out_len)
        theta = math.radians(min(170.0, abs(float(turn_deg))))
        r = TURN_ARC_RADIUS_M
        t = r * math.tan(theta / 2.0)
        t_max = max(2.0, 0.6 * leg_out_len)              # çıkış bacağından taşma
        if t > t_max:
            t = t_max
            r = t / math.tan(theta / 2.0)
        left = float(turn_deg) < 0.0                     # pusulada negatif fark = sola
        # Köşe kesme derinliği: apeksin köşeden içeri girme mesafesi.
        # Sınırı aşarsa köşeyi açıortay boyunca dışa kaydır (kesme tarafının tersi).
        depth = r * (1.0 / max(1e-6, math.cos(theta / 2.0)) - 1.0)
        d_out = max(0.0, depth - TURN_ARC_MAX_INNER_CUT_M)
        sin_half = math.sin(theta / 2.0)
        if sin_half > 1e-6:
            d_out = min(d_out, TURN_ARC_MAX_OUT_SWING_M / sin_half)
        bx, by = u_out[0] - u_in[0], u_out[1] - u_in[1]  # açıortay (kesme tarafına bakar)
        bl = math.hypot(bx, by)
        ox, oy = ((-bx / bl * d_out, -by / bl * d_out) if (bl > 1e-6 and d_out > 0.0) else (0.0, 0.0))
        t1 = (ox - u_in[0] * t, oy - u_in[1] * t)        # giriş teğet noktası
        t2 = (ox + u_out[0] * t, oy + u_out[1] * t)      # çıkış teğet noktası
        nrm = (-u_in[1], u_in[0]) if left else (u_in[1], -u_in[0])
        cx, cy = t1[0] + nrm[0] * r, t1[1] + nrm[1] * r  # yay merkezi
        a1 = math.atan2(t1[1] - cy, t1[0] - cx)
        a2 = math.atan2(t2[1] - cy, t2[0] - cx)
        sweep = a2 - a1
        if left and sweep < 0.0:
            sweep += 2.0 * math.pi
        if not left and sweep > 0.0:
            sweep -= 2.0 * math.pi
        pts: list[tuple[float, float]] = []
        n_pre = max(1, int(TURN_ARC_PRE_M / 2.0))
        for i in range(n_pre, 0, -1):
            # Dışa kayma yaklaşma boyunca 0 -> tam değere rampalanır: uzak uçta
            # şerit merkezinde kal, T1'e doğru yumuşakça dışa süzül (ani kırış olmasın).
            back = 2.0 * i
            scale = max(0.0, 1.0 - back / TURN_ARC_PRE_M)
            px_ = ox * scale - u_in[0] * (t + back)
            py_ = oy * scale - u_in[1] * (t + back)
            pts.append((px_, py_))
        n_arc = max(4, int(abs(sweep) * r))              # ~1 m aralıklı örnekleme
        for i in range(n_arc + 1):
            a = a1 + sweep * i / n_arc
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        s_exit = 0.0  # T2'ye kadar kümülatif yol (pre + yay) — dönüş bitiş eşiği
        for i in range(len(pts) - 1):
            s_exit += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        n_post = max(1, int(TURN_ARC_POST_M / 2.0))
        for i in range(1, n_post + 1):
            fwd = 2.0 * i
            scale = max(0.0, 1.0 - fwd / TURN_ARC_POST_M)
            pts.append((ox * scale + u_out[0] * (t + fwd), oy * scale + u_out[1] * (t + fwd)))
        self._set_turn_path(pts, (lat0, lon0))
        self._turn_arc_s_exit = s_exit
        self._turn_arc_s_here = 0.0

    def _turn_late_gain(self) -> float:
        """GEÇ tetiklenen kavşak dönüşünde steer kazancı. Köşe ancak önceki wp geçilince
        current olduğundan dönüş ~6 m kala başlıyor (10 m yerine); yakınlıkla orantılı
        güçlendirme catch-up sağlar. Roundabout muaf.
        Yay çıkışına (T2) son 2.5 m kala kazanç yumuşakça 1.0x'e iner; böylece çıkışta
        tam kilit (-1.00) ile şerit takibine teslim edip karşı şeride savurma önlenir.
        Kazanç = clamp(TURN_ENGAGE_REF / engage_dist, 1.0, TURN_LATE_MAX_GAIN).
          10 m -> 1.00x,  6 m -> 1.67x,  ≤5.6 m -> 1.80x (tavan)."""
        if self._turn_is_roundabout or self._turn_engage_dist is None:
            return 1.0
        d = max(1.0, float(self._turn_engage_dist))
        gain = max(1.0, min(TURN_LATE_MAX_GAIN, TURN_ENGAGE_REF / d))
        s_exit = float(getattr(self, "_turn_arc_s_exit", 0.0) or 0.0)
        s_here = float(getattr(self, "_turn_arc_s_here", 0.0) or 0.0)
        if s_exit > 0.0 and s_here > (s_exit - 2.5):
            # s_exit - 2.5 -> tam kazanç; s_exit ve sonrası -> 1.00x
            rem = max(0.0, (s_exit - s_here) / 2.5)
            gain = 1.0 + (gain - 1.0) * rem
        return gain

    def _turn_arc_steering(self, pos: GpsPosition) -> float | None:
        """Dönüş yayı üzerinde lookahead noktasına nişan + yaydan yanal sapma düzeltmesi."""
        if not self._turn_path or self._turn_path_origin is None:
            return None
        lat0, lon0 = self._turn_path_origin
        px, py = self._ll_to_enu_m(pos.lat, pos.lon, lat0, lon0)
        pts = self._turn_path
        cached_segs = getattr(self, "_turn_path_segs", None)
        if cached_segs is not None and len(cached_segs[0]) == len(pts) - 1:
            segs, total_s = cached_segs
        else:
            segs = []
            s_acc = 0.0
            for i in range(len(pts) - 1):
                ax, ay = pts[i]
                bx, by = pts[i + 1]
                dx, dy = bx - ax, by - ay
                seg2 = dx * dx + dy * dy
                seg = math.sqrt(seg2)
                segs.append((ax, ay, dx, dy, seg, seg2, s_acc))
                s_acc += seg
            total_s = s_acc

        best_d2 = float("inf")
        s_here = None
        for ax, ay, dx, dy, seg, seg2, s_acc in segs:
            if seg < 1e-9:
                continue
            tt = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg2))
            qx, qy = ax + tt * dx, ay + tt * dy
            d2 = (px - qx) ** 2 + (py - qy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                s_here = s_acc + tt * seg
        if s_here is None:
            return None
        self._turn_arc_s_here = float(s_here)
        lookahead = RB_LOOKAHEAD_M if self._turn_is_roundabout else TURN_ARC_LOOKAHEAD_M
        s_target = min(total_s, s_here + lookahead)
        tx, ty = pts[-1]
        for ax, ay, dx, dy, seg, _seg2, s_acc in segs:
            if s_acc + seg >= s_target and seg > 1e-9:
                f = (s_target - s_acc) / seg
                tx = ax + f * dx
                ty = ay + f * dy
                break
        # Pure pursuit: hedefe bakış açısından gereken eğrilik -> tekerlek açısı.
        # Düz-bacak kazancı (b_err/90) 3.5 m'lik yayı süremez: yay ~0.85 oran ister,
        # küçük açı hatası o kazançla asla bu değeri üretemez.
        des_bearing = math.degrees(math.atan2(tx - px, ty - py))  # atan2(E,N) = pusula
        alpha = math.radians(_angle_diff_deg(des_bearing, float(pos.heading_deg)))  # + = sağda
        ld = max(1.0, math.hypot(tx - px, ty - py))
        kappa = 2.0 * math.sin(alpha) / ld
        delta = math.atan(kappa * WHEELBASE_M)           # + = sağ teker açısı
        # GEÇ tetikleme telafisi: yakın başlayan dönüşte steer'i güçlendir (yalnız
        # kavşak; roundabout muaf). Kazanç pure-pursuit TALEBİYLE ölçeklenir — hizalanınca
        # talep küçülür, kazanç etkisiz kalır (kendini sınırlar), çıkışta aşırı kırış yok.
        steer = delta / MAX_STEER_RAD * self._turn_late_gain()
        return max(-1.0, min(1.0, steer))

    def _is_roundabout_pt(self, p) -> bool:
        """Plan noktası döner kavşak halka düğümü mü? (graph düğümlerine snap'li
        rota noktaları koordinat eşleşmesiyle bulunur — 7 hane, graph yuvarlamasıyla aynı)"""
        if not self._rb_keys or p is None:
            return False
        return (round(float(p.lat), 7), round(float(p.lon), 7)) in self._rb_keys

    def _begin_roundabout(self, idx: int, wp_state) -> None:
        """Halka boyunca plan noktalarından pure-pursuit izi kur ve PLAN önceliğini aç.
        İz: yaklaşma ön-koşusu + halka düğümleri + çıkış yolu ilk düğümü + lookahead
        payı. Bitiş eşiği (s_exit) çıkış yolu düğümüne ulaşmaktır — sonrası şerit."""
        n = len(self._plan_points)
        if idx >= n:
            return
        k = idx
        while k + 1 < n and self._is_roundabout_pt(self._plan_points[k + 1]):
            k += 1
        exit_idx = min(n - 1, k + 1)  # halkadan sonraki ilk normal yol noktası
        i0 = max(0, idx - 1)
        origin = self._plan_points[idx]
        lat0, lon0 = float(origin.lat), float(origin.lon)
        seg = self._plan_points[i0:exit_idx + 1]
        pts = [self._ll_to_enu_m(float(p.lat), float(p.lon), lat0, lon0) for p in seg]
        if len(pts) < 2:
            return
        # ── HALKA İZİNİ DIŞARI KAYDIR (bkz. RB_LANE_RADIUS_M) ──
        # Yalnız halka düğümleri kaydırılır; giriş/çıkış bacakları yerinde kalır.
        # İlk ve son 2 halka düğümü kademeli (0.25 -> 0.75 -> 1.00) rampalanır ki
        # girişte/çıkışta ani +1.2 m zıplama ve S-salınımı oluşmasın; halka gövdesi
        # tam RB_LANE_RADIUS_M (8.0 m) bandında kalır.
        if self._rb_center_ll is not None:
            ccx, ccy = self._ll_to_enu_m(self._rb_center_ll[0], self._rb_center_ll[1],
                                         lat0, lon0)
            rb_indices = [i for i, p in enumerate(seg) if self._is_roundabout_pt(p)]
            n_rb = len(rb_indices)
            for pos_in_rb, i in enumerate(rb_indices):
                dx, dy = pts[i][0] - ccx, pts[i][1] - ccy
                r = math.hypot(dx, dy)
                if r < 1e-6:
                    continue
                if n_rb >= 5:
                    dist_edge = min(pos_in_rb, n_rb - 1 - pos_in_rb)
                    blend = 0.25 if dist_edge == 0 else (0.75 if dist_edge == 1 else 1.0)
                else:
                    blend = 1.0
                target_r = r + blend * (RB_LANE_RADIUS_M - r)
                pts[i] = (ccx + dx / r * target_r,
                          ccy + dy / r * target_r)
        # Yaklaşma ön-koşusu: ilk bacak yönünde geriye uzat (araç halkaya varmadan
        # önce de izin üzerine projeksiyon alabilsin)
        ux, uy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
        ul = math.hypot(ux, uy)
        n_pre = 0
        if ul > 1e-6:
            ux, uy = ux / ul, uy / ul
            n_pre = max(1, int(TURN_ARC_PRE_M / 2.0))
            pre = [(pts[0][0] - ux * 2.0 * i, pts[0][1] - uy * 2.0 * i) for i in range(n_pre, 0, -1)]
            pts = pre + pts
        # Bitiş eşiği: halkanın SON düğümü + bağlanma payı — araç çıkış yoluna
        # oturunca kontrol şeride döner (çıkış yolunu plan ile sürmeye gerek yok)
        last_ring_i = n_pre + (k - i0)
        s_exit = 0.0
        for i in range(min(last_ring_i, len(pts) - 1)):
            s_exit += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        s_exit += 4.0
        # Çıkış sonrası düz koşu (lookahead payı)
        vx, vy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        vl = math.hypot(vx, vy)
        if vl > 1e-6:
            vx, vy = vx / vl, vy / vl
            bx, by = pts[-1]
            n_post = max(1, int(TURN_ARC_POST_M / 2.0))
            for i in range(1, n_post + 1):
                pts.append((bx + vx * 2.0 * i, by + vy * 2.0 * i))
        self._turn_active = True
        self._turn_suppress_priority = False   # halka TAM öncelik ister (viraj bayrağı taşınmasın)
        self._turn_is_roundabout = True
        self._turn_wp_index = idx
        self._turn_rb_exit_idx = int(exit_idx)
        self._set_turn_path(pts, (lat0, lon0))
        self._turn_arc_s_exit = s_exit
        self._turn_arc_s_here = 0.0
        self.get_logger().info(
            f"DÖNER KAVŞAK başlıyor: wp[{idx}..{exit_idx}] halka={k - idx + 1} düğüm "
            f"iz={s_exit:.1f}m — plan önceliği (pure pursuit)"
        )

    def _route_unstable(self) -> bool:
        """Rota yeniden hesaplanıyor mu / kısıt altında rota bulunamadı mı?
        True iken kavşak dönüşü tetiklenmez, aktif dönüş bırakılır (şerit takibi sürer)."""
        return self._now_s() < self._route_unstable_until

    def _update_turn_state(self, wp_state) -> None:
        """
        Kavşak dönüş tespiti. Giriş bacağı ROTA GEOMETRİSİNDEN alınır (önceki wp ->
        aktif wp) — araç->waypoint bearing'i DEĞİL: o, waypoint'e yaklaşırken küçük
        yanal sapmalarda bile şişip sahte dönüş tetikliyordu (araç durak yapısına
        dönüp kilitleniyordu). Çıkış
        bacağı aktif wp -> sonraki wp. Açı TURN_MIN_ANGLE_DEG'i aşıyorsa, waypoint
        yaklaşıldıysa VE nokta gerçek bir kavşaksa (_is_junction) turn_active=True.
        Waypoint geçilip (advance) araç yeni bacağa hizalanınca biter. Sinyali
        vehicle_controller PLAN önceliği olarak kullanır.
        """
        idx = int(wp_state.wp_index)

        # ── ROTA OTURMAMIŞ: dönüş yok, kontrol şerit takibinde (bkz. ROUTE_UNSTABLE_HOLD_S) ──
        # Halka MUAF: halka izinin ortasında bırakmak aracı adaya sokar; halka zaten
        # rota kısıtından etkilenmiyor.
        if self._route_unstable() and not self._turn_is_roundabout:
            if self._turn_active:
                self.get_logger().warn(
                    f"ROTA YENİDEN HESAPLANIYOR: dönüş bırakıldı wp[{idx}] — şerit takibine geçildi"
                )
                self._turn_active = False
                self._turn_wp_index = None
                self._clear_turn_path()
            return

        if self._turn_active and self._turn_is_roundabout:
            # Döner kavşak: hizalanma koşulu KULLANILMAZ — halka üzerinde araç
            # sıradaki yoğun wp'lere sık sık hizalanır, erken bırakma olur.
            # Bitiş: izin sonuna (çıkış yolu noktası) ulaşmak ya da çıkış wp'sinin
            # manager'ca geçilmesi. Sonra kontrol şerit takibine döner.
            arc_done = (
                self._turn_path is not None
                and self._turn_arc_s_here >= self._turn_arc_s_exit
            )
            passed_exit = (
                self._turn_rb_exit_idx is not None and idx > int(self._turn_rb_exit_idx)
            )
            if arc_done or passed_exit or self._turn_path is None:
                self.get_logger().info(
                    f"DÖNER KAVŞAK bitti: wp[{idx}] "
                    f"{'iz tamamlandı' if arc_done else 'çıkış wp geçildi'} — şerit takibine dönüldü"
                )
                self._turn_active = False
                self._turn_is_roundabout = False
                self._turn_rb_exit_idx = None
                self._turn_wp_index = None
                self._clear_turn_path()
            return

        if self._turn_active:
            if self._turn_wp_index is not None and idx != self._turn_wp_index:
                # Bitiş: yeni bacağa hizalanma YA DA yayın çıkış teğetini (T2) geçme.
                # Yalnız hizalanma beklemek dönüşü geciktiriyor: araç yola oturduğu hâlde
                # waypoint yanda kaldığından b_err geç küçülüyor.
                right = bool(self._turn_is_right)
                lead = TURN_ARC_RELEASE_LEAD_RIGHT_M if right else TURN_ARC_RELEASE_LEAD_M
                align = TURN_EXIT_ALIGN_DEG_RIGHT if right else TURN_EXIT_ALIGN_DEG
                arc_done = (
                    self._turn_path is not None
                    and self._turn_arc_s_here >= max(0.0, self._turn_arc_s_exit - lead)
                )
                aligned = abs(float(wp_state.bearing_error_deg)) <= align
                post_done = (
                    self._turn_path is not None
                    and self._turn_arc_s_here >= (self._turn_arc_s_exit + TURN_ARC_POST_MAX_HOLD_M)
                )
                if (arc_done and aligned) or post_done or (self._turn_path is None and aligned):
                    reason = (
                        "yay+hiza tamamlandı" if (arc_done and aligned)
                        else ("çıkış uzantısı sonu" if post_done else "yeni bacağa hizalandı")
                    )
                    self.get_logger().info(
                        f"DÖNÜŞ bitti: wp[{idx}] {'SAĞ' if right else 'SOL'} "
                        f"{reason} "
                        f"(b_err={wp_state.bearing_error_deg:+.0f}°, eşik={align:.0f}°)"
                    )
                    self._turn_active = False
                    self._turn_wp_index = None
                    self._clear_turn_path()
            return

        cur = wp_state.current_wp
        nxt = wp_state.next_wp
        if cur is None:
            return
        # Döner kavşak girişi: aktif hedef halka düğümüyse plan önceliğine geç. Halka,
        # kavşak dönüşüyle aynı mekanizmayla izlenir; çıkış yoluna bağlanınca kontrol
        # şeride bırakılır.
        if (
            self._is_roundabout_pt(cur)
            and float(wp_state.distance_to_wp_m) <= TURN_ENGAGE_DISTANCE_M
        ):
            self._begin_roundabout(idx, wp_state)
            return
        if nxt is None:
            return
        leg_out = _bearing_deg(float(cur.lat), float(cur.lon), float(nxt.lat), float(nxt.lon))
        prev = self._plan_points[idx - 1] if 1 <= idx < len(self._plan_points) else None
        if prev is not None:
            leg_in = _bearing_deg(float(prev.lat), float(prev.lon), float(cur.lat), float(cur.lon))
        else:
            leg_in = float(wp_state.bearing_to_wp_deg)  # ilk wp: geometri yok, pos->wp
        turn_deg = _angle_diff_deg(leg_out, leg_in)
        if abs(turn_deg) >= TURN_MIN_ANGLE_DEG and float(wp_state.distance_to_wp_m) <= TURN_ENGAGE_DISTANCE_M:
            # Kavşak: yay + TURN önceliği (şerit görünse bile plan sürer).
            # Viraj (kavşak değil): yay kurulur ama TURN önceliği YOK -> şerit iyiyken LANE
            # sürer; yay yalnızca şerit düşünce PLAN'ın steering_ref'i olarak virajı takip
            # eder (eskiden düz nişan alıp virajı kesiyordu).
            self._turn_suppress_priority = (
                not self._is_junction(cur) and abs(turn_deg) < TURN_FORCE_PRIORITY_DEG
            )
            self._turn_active = True
            self._turn_wp_index = idx
            # Pusula farkı: + = SAĞ, − = SOL. Çıkış koşulu yöne göre ayrışır.
            self._turn_is_right = bool(turn_deg > 0.0)
            # Tetikleme anındaki mesafe: dönüş geç fark edilirse (köşe ancak önceki wp
            # geçilince current olur -> ~6 m kala) steer bu mesafeye göre güçlendirilir
            # (bkz. _turn_arc_steering / _turn_late_gain). Halka arc'ı bunun dışında.
            self._turn_engage_dist = float(wp_state.distance_to_wp_m)
            try:
                self._build_turn_arc(cur, nxt, leg_in, turn_deg)
            except Exception as e:
                self._clear_turn_path()
                self.get_logger().warn(f"Dönüş yayı üretilemedi ({e}) — wp steering'e düşüldü")
            if self._curve_skip_logged_idx != idx:
                self._curve_skip_logged_idx = idx
                _kind = "VİRAJ (şerit takibi, şerit düşerse yay yedeği)" if self._turn_suppress_priority else "DÖNÜŞ başlıyor"
                self.get_logger().info(
                    f"{_kind}: wp[{idx}] '{cur.name}' açı={turn_deg:+.0f}° "
                    f"mesafe={wp_state.distance_to_wp_m:.1f}m "
                    f"kazanç={self._turn_late_gain():.2f}x "
                    f"yay={'ok (%d nokta)' % len(self._turn_path) if self._turn_path else 'yok'}"
                )

    def _restr_sig(self) -> tuple | None:
        """Aktif dönüş kısıtının kimliği (bloklanan yönler + zorunlu yön). Kısıt yoksa/
        izinliyse None. Aynı imza = aynı tabela -> tekrar replan gerekmez (rota kilitli)."""
        tp = self._turn_perm
        if tp is None:
            return None
        blocked = tuple(sorted(k for k in ("left", "straight", "right") if not bool(tp.get(k, True))))
        forced = tp.get("forced_direction")
        if not blocked and not forced:
            return None
        return (blocked, forced)

    def _offroute_watchdog(self, pos: GpsPosition, wp_state, park_mode: bool):
        """
        Rotadan sapma bekçisi: aktif hedefe mesafe, o hedef için görülen minimumun
        OFF_ROUTE_MARGIN_M üstüne çıkarsa (kaçırılan dönüş vb.) mevcut konumdan
        rota yeniden planlanır. Başarılıysa güncel (wp_state, mission_dec) döner.
        """
        idx = int(wp_state.wp_index)
        dist = float(wp_state.distance_to_wp_m)
        if idx != self._min_dist_wp_idx:
            self._min_dist_wp_idx = idx
            self._min_dist_to_wp = dist
            return None
        self._min_dist_to_wp = min(self._min_dist_to_wp, dist)

        if park_mode or self._route_graph is None or self._base_plan is None:
            return None
        if dist <= self._min_dist_to_wp + OFF_ROUTE_MARGIN_M:
            return None
        now_m = self._now_s()
        if (now_m - self._last_offroute_replan_t) < OFF_ROUTE_REPLAN_COOLDOWN_S:
            return None
        self._last_offroute_replan_t = now_m
        self.get_logger().warn(
            f"ROTADAN SAPMA: wp[{idx}] mesafe {dist:.1f}m (görülen min {self._min_dist_to_wp:.1f}m) "
            f"— konumdan yeniden planlanıyor"
        )
        try:
            new_plan = route_remaining_mission_via_graph(
                self._base_plan,
                self._route_graph,
                current_lat=pos.lat,
                current_lon=pos.lon,
                start_index=self._mission_idx,
                blocked_edges=set(self._blocked_edges),
                fallback_to_original_on_failure=False,
                tunnel_mandatory=self._effective_tunnel_mandatory(),
            )
        except Exception as e:
            self.get_logger().error(f"OFF-ROUTE REPLAN başarısız: {e}")
            return None
        if not new_plan.points:
            self.get_logger().error("OFF-ROUTE REPLAN: no_route (son plan korundu)")
            return None
        self._manager = self._make_manager(new_plan)
        self._plan_points = list(new_plan.points)
        self._reset_route_tracking()
        self.get_logger().warn(f"OFF-ROUTE REPLAN: ok -> new_route_waypoints={len(new_plan.points)}")
        return self._manager.update(pos, now_s=self._now_s())

    def _apply_turn_permissions(
        self, steer: float, dist_to_wp_m: float, *, current_wp=None
    ) -> tuple[float, float]:
        """
        Tabela bazlı dönüş kısıtlarını waypoint'e yaklaşırken steer/speed üzerinde uygula.
        Çıktı: (steer, speed_multiplier)
        """
        if self._turn_perm is None:
            return steer, 1.0
        if dist_to_wp_m > TURN_RULE_APPLY_DISTANCE_M:
            return steer, 1.0

        # Kısıt belirli bir kavşağa bağlandıysa, o kavşaktan uzaktaki başka bir
        # kavşağın dönüşüne uygulanmasın.
        restr_j = getattr(self, "_restr_junction", None)
        if restr_j is not None and current_wp is not None:
            jx, jy = self._ll_to_enu_m(
                float(current_wp.lat), float(current_wp.lon), restr_j[0], restr_j[1]
            )
            if math.hypot(jx, jy) > TURN_RULE_APPLY_DISTANCE_M:
                return steer, 1.0

        # Döner kavşak halkası veya bu kısıtla zaten başarıyla replan edilmiş rotanın
        # aktif dönüş yayı (TURN) kendi meşru dönüşünü eski kısıtla 0'a kilitlemesin.
        if getattr(self, "_turn_active", False):
            if getattr(self, "_turn_is_roundabout", False):
                return steer, 1.0
            cur_sig = self._restr_sig()
            if cur_sig is not None and cur_sig == getattr(self, "_replanned_restr_sig", None):
                return steer, 1.0

        forced = self._turn_perm.get("forced_direction")
        left_ok = bool(self._turn_perm.get("left", True))
        straight_ok = bool(self._turn_perm.get("straight", True))
        right_ok = bool(self._turn_perm.get("right", True))

        # forced_direction: left/right/straight/pass_left/pass_right/roundabout
        if forced == "left":
            return min(steer, -0.6), 0.7
        if forced == "right":
            return max(steer, 0.6), 0.7
        if forced == "straight":
            return 0.0, 0.7
        if forced == "pass_left":
            return min(steer, -0.35), 0.8
        if forced == "pass_right":
            return max(steer, 0.35), 0.8
        if forced == "roundabout":
            # Basit yaklaşım: hız düşür, steer'i sınırlama (roundabout için özel planner gerekebilir)
            return steer, 0.6

        # Yasak dönüşleri “yumuşak” şekilde engelle (tam replanning yok; güvenli yavaşlama)
        if not left_ok and steer < -0.2:
            return 0.0, 0.6
        if not right_ok and steer > 0.2:
            return 0.0, 0.6
        if not straight_ok and abs(steer) < 0.2:
            return (0.35 if right_ok else (-0.35 if left_ok else 0.0)), 0.6

        return steer, 1.0

    def _yaw_to_heading_deg(self, raw_deg: float) -> float:
        """Quaternion yaw (derece) -> pusula heading. ENU yaw ise (90-yaw) yansıması uygulanır."""
        if self._heading_is_enu:
            raw_deg = 90.0 - raw_deg
        return (raw_deg + self._heading_offset) % 360.0

    def _get_heading_source(self) -> str:
        hs = getattr(self, "_heading_source", None)
        if hs is None:
            hs = str(self.get_parameter("heading_source").value).strip().lower()
            self._heading_source = hs
        return hs

    def _imu_cb(self, msg: Imu) -> None:
        if self._get_heading_source() != "imu":
            return
        q = msg.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        raw_deg = math.degrees(math.atan2(siny, cosy)) % 360.0
        self._heading_deg = self._yaw_to_heading_deg(raw_deg)

    def _final_odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not (math.isfinite(p.x) and math.isfinite(p.y)):
            return
        self._final_odom_stamp = self._now_s()
        yaw_valid = math.isfinite(q.w) and math.isfinite(q.x) and math.isfinite(q.y) and math.isfinite(q.z)
        yaw_rad = (
            math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            if yaw_valid else 0.0
        )
        # final_odom base_link'i verir (URDF: merkez eksen y=-0.675); rota merkez eksenindedir.
        center_off = float(getattr(self, "_base_to_center_y", BASE_TO_CENTER_Y))
        cx, cy = base_to_center_xy(float(p.x), float(p.y), yaw_rad, center_off)
        self._odom_lat = self._datum_lat_deg + cy / self._m_per_deg_lat
        self._odom_lon = self._datum_lon_deg + cx / self._m_per_deg_lon

        if self._get_heading_source() == "final_odom" and yaw_valid:
            raw_deg = math.degrees(yaw_rad) % 360.0
            self._heading_deg = self._yaw_to_heading_deg(raw_deg)

        if self._last_ctrl_xy is None or math.hypot(
            cx - self._last_ctrl_xy[0], cy - self._last_ctrl_xy[1]
        ) >= CONTROL_STEP_M:
            self._last_ctrl_xy = (cx, cy)
            self._step_control(self._odom_lat, self._odom_lon)

    def _gps_cb(self, msg: NavSatFix) -> None:
        lat = float(msg.latitude)
        lon = float(msg.longitude)
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return
        self._gps_stamp = self._now_s()
        self._last_ctrl_xy = (
            (lon - self._datum_lon_deg) * self._m_per_deg_lon,
            (lat - self._datum_lat_deg) * self._m_per_deg_lat,
        )
        self._step_control(lat, lon)

    def _step_control(self, lat: float, lon: float) -> None:
        if self._manager is None:
            self._publish(0.0, 0.0, "no_mission", False, False, 0.0)
            return

        if self._require_go and not self._go_ok:
            # Go gelmeden görev başlamasın: steering ref yayınla ama speed=0 ver
            pos0 = GpsPosition(lat=lat, lon=lon, heading_deg=self._heading_deg)
            wp_state, mission_dec = self._manager.update(pos0, now_s=self._now_s())
            self._last_steering = float(wp_state.steering_ref)
            self._last_speed = 0.0
            self._last_task = "waiting_go"
            self._publish(self._last_steering, 0.0, self._last_task, False, mission_dec.park_mode, mission_dec.park_remaining_s)
            return

        pos = GpsPosition(lat=lat, lon=lon, heading_deg=self._heading_deg)
        _cur_graph_node: int | None = None
        if self._route_graph is not None:
            try:
                _cur_graph_node = int(nearest_node_id(self._route_graph, lat=pos.lat, lon=pos.lon))
            except Exception:
                _cur_graph_node = None
        self._update_tunnel_progress(pos.lat, pos.lon, cur_node=_cur_graph_node)
        # Base mission ilerleme (routing resetlerini güvenli yapmak için)
        if self._base_plan is not None:
            self._mission_idx = advance_mission_index_by_position(
                self._base_plan, start_index=self._mission_idx, lat=pos.lat, lon=pos.lon
            )

        wp_state, mission_dec = self._manager.update(pos, now_s=self._now_s())

        # Dönüş kısıtı kavşak-kapsamı: kısıt uygulanan kavşak geçildiyse temizlet
        self._track_restriction_junction(pos, wp_state)

        # Kısıt kalktıysa rota kilidini bırak (sonraki YENİ tabela tekrar replan yapabilsin)
        _restr_sig = self._restr_sig()
        if _restr_sig is None:
            self._replanned_restr_sig = None
            self._replanned_restr_node = None

        if not self._entry_blocked or (
            _cur_graph_node is not None and _cur_graph_node != self._entry_replanned_node
        ):
            self._entry_replanned_node = None

        _restr_already_replanned = (
            _restr_sig == self._replanned_restr_sig
            and _cur_graph_node == self._replanned_restr_node
        )

        # Replanning:
        # - road_blocked: edge blocking
        # - turn_permissions: temporary blocked outgoing edges at current node (approaching waypoint)
        # - Aynı tabela+düğüm için rota BİR KEZ kurulduysa tekrar replan YOK (rota kilitli);
        #   ancak araç durak/ara düğüm sonrası asıl kavşak düğümüne geldiğinde (cur_node
        #   değiştiyse) o kavşağın yasaklı çıkışını da bloke edebilmek için replan açılır.
        do_replan = (
            self._route_graph is not None
            and self._base_plan is not None
            and not bool(mission_dec.park_mode)
            and self._durak_phase == "idle"
            and (
                self._road_blocked
                or (self._entry_blocked and _cur_graph_node != self._entry_replanned_node)
                or (
                    _restr_sig is not None
                    and not _restr_already_replanned
                    and (
                        float(wp_state.distance_to_wp_m) <= TURN_RULE_APPLY_DISTANCE_M
                        or self._restr_junction is not None
                    )
                )
            )
            # Rota bulunamadıysa her GPS karesinde yeniden denemeyelim (replan fırtınası);
            # soğuma bitene kadar eski planla devam, dönüş zaten bastırık.
            and self._now_s() >= self._no_route_until
        )
        if do_replan:
            try:
                cur_node = (
                    int(_cur_graph_node)
                    if _cur_graph_node is not None
                    else int(nearest_node_id(self._route_graph, lat=pos.lat, lon=pos.lon))
                )
                outgoing = self._route_graph.adj.get(int(cur_node), [])
                # "Önümüzdeki" waypoint'i edge olarak bloke et (directed) — SADECE yol
                # gerçekten kapalıysa ve düğümün 1'den fazla çıkışı varsa.
                if self._road_blocked and len(outgoing) > 1 and wp_state.current_wp is not None:
                    nxt_node = int(nearest_node_id(self._route_graph, lat=float(wp_state.current_wp.lat), lon=float(wp_state.current_wp.lon)))
                    if cur_node != nxt_node:
                        self._blocked_edges.add((cur_node, nxt_node))
                    elif wp_state.next_wp is not None:
                        next_nxt = int(nearest_node_id(self._route_graph, lat=float(wp_state.next_wp.lat), lon=float(wp_state.next_wp.lon)))
                        if cur_node != next_nxt:
                            self._blocked_edges.add((cur_node, next_nxt))

                # Girilmez: kalıcı _blocked_edges'e ASLA ekleme, sadece bu replan için
                # geçici entry_blocks kur (düğümde en az 1 çıkış açık kalmalı).
                entry_blocks: set[tuple[int, int]] = set()
                if self._entry_blocked and len(outgoing) > 1 and wp_state.current_wp is not None:
                    nxt_node = int(nearest_node_id(self._route_graph, lat=float(wp_state.current_wp.lat), lon=float(wp_state.current_wp.lon)))
                    if cur_node != nxt_node:
                        entry_blocks.add((cur_node, nxt_node))
                    elif wp_state.next_wp is not None:
                        next_nxt = int(nearest_node_id(self._route_graph, lat=float(wp_state.next_wp.lat), lon=float(wp_state.next_wp.lon)))
                        if cur_node != next_nxt:
                            entry_blocks.add((cur_node, next_nxt))
                    if len(entry_blocks) >= len(outgoing):
                        entry_blocks.clear()

                turn_blocks = self._turn_blocked_edges(cur_node=cur_node, heading_deg=float(self._heading_deg))
                # Kısıt yoksa replan boş iş: turn_perm artık sürekli yayınlandığından
                # (izin verici olsa bile) bu dal aksi hâlde her waypoint yaklaşmasında
                # 0.8 s'de bir aynı rotayı yeniden üretip manager'ı sıfırlar.
                if not turn_blocks and not entry_blocks and not self._road_blocked:
                    if self._entry_blocked:
                        self._entry_replanned_node = int(cur_node)
                    raise RuntimeError("replan debounce")
                sig = json.dumps(
                    {
                        "road_blocked": bool(self._road_blocked),
                        "entry_blocked": bool(self._entry_blocked),
                        "entry_blocks_n": len(entry_blocks),
                        "turn_perm": self._turn_perm,
                        "turn_blocks_n": len(turn_blocks),
                        "mission_idx": int(self._mission_idx),
                        "cur_node": int(cur_node),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                now_m = self._now_s()
                if (not self._road_blocked) and sig == self._last_turn_replan_sig and (now_m - self._last_turn_replan_t) < 0.8:
                    raise RuntimeError("replan debounce")

                # Buradan sonra rota gerçekten yeniden hesaplanıyor: kısıt altındaki
                # eski plan hâlâ yasak dönüşü gösterdiğinden dönüş önceliğini bırak,
                # kontrolü şerit takibine ver.
                if not self._route_unstable():
                    self.get_logger().warn("ROTA YENİDEN HESAPLANIYOR — dönüş bastırıldı")
                self._route_unstable_until = now_m + ROUTE_UNSTABLE_HOLD_S

                # fallback=False: rota bulunamazsa ham görev noktalarına DÜŞME —
                # aşağıdaki else dalı son geçerli rotayı korur (ham 5 nokta ile
                # manager'ı değiştirmek ara waypoint'leri ve tünel şartını kaybettirir).
                was_entry_blocked = bool(self._entry_blocked)
                new_plan = route_remaining_mission_via_graph(
                    self._base_plan,
                    self._route_graph,
                    current_lat=pos.lat,
                    current_lon=pos.lon,
                    start_index=self._mission_idx,
                    blocked_edges=set(self._blocked_edges) | set(turn_blocks) | set(entry_blocks),
                    fallback_to_original_on_failure=False,
                    tunnel_mandatory=self._effective_tunnel_mandatory(),
                )
                if (
                    not self._road_blocked
                    and not self._entry_blocked
                    and new_plan.points
                    and len(new_plan.points) == len(self._plan_points)
                    and all(
                        abs(float(a.lat) - float(b.lat)) < 1e-9 and abs(float(a.lon) - float(b.lon)) < 1e-9
                        for a, b in zip(new_plan.points, self._plan_points)
                    )
                ):
                    # Aynı rota geldi: manager'ı resetleme. Kısıt aktifken her ~1 s'de
                    # aynı rotayla reset, arrived/park sinyallerini titretiyor ve wp
                    # ilerlemesini kaybettiriyor.
                    self._last_turn_replan_sig = sig
                    self._last_turn_replan_t = now_m
                    raise RuntimeError("replan debounce")
                if new_plan.points:
                    self._manager = self._make_manager(new_plan)
                    self._plan_points = list(new_plan.points)
                    self._road_blocked = False
                    self._entry_blocked = False
                    if was_entry_blocked:
                        self._entry_replanned_node = int(cur_node)
                    self._last_turn_replan_sig = sig
                    self._last_turn_replan_t = now_m
                    # Bu kısıt (tabela) için rota kuruldu: aynı kısıt görünürken bir daha
                    # replan yapma (rota kilitli). Yeni/başka tabela gelirse imza değişip
                    # tekrar planlanır.
                    if _restr_sig is not None:
                        self._replanned_restr_sig = _restr_sig
                        self._replanned_restr_node = int(cur_node)
                    self._reset_route_tracking()
                    wp_state, mission_dec = self._manager.update(pos, now_s=self._now_s())
                    # Rota oturdu: dönüşler tekrar açılabilir.
                    self._route_unstable_until = 0.0
                    self._no_route_until = 0.0
                    self.get_logger().warn(
                        f"REPLAN: ok -> new_route_waypoints={len(new_plan.points)} blocked_edges={len(self._blocked_edges)} turn_blocks={len(turn_blocks)} entry_blocks={len(entry_blocks)}"
                    )
                else:
                    # No route under constraints: keep last good plan/manager, keep moving.
                    # Dönüş bastırık kalır (rota oturmadı) + soğuma: her karede tekrar deneme.
                    if was_entry_blocked:
                        self._entry_replanned_node = int(cur_node)
                    self._no_route_until = now_m + NO_ROUTE_COOLDOWN_S
                    self._route_unstable_until = max(
                        self._route_unstable_until, now_m + NO_ROUTE_COOLDOWN_S + ROUTE_UNSTABLE_HOLD_S
                    )
                    self.get_logger().error(
                        f"REPLAN: no_route (kept last plan) blocked_edges={len(self._blocked_edges)} turn_blocks={len(turn_blocks)} entry_blocks={len(entry_blocks)}"
                    )
            except Exception as e:
                if str(e) != "replan debounce":
                    self.get_logger().error(f"REPLAN başarısız: {e}")

        # Rotadan sapma bekçisi (gerekirse konumdan replan) + kavşak dönüş tespiti.
        # manager.update tek kez, satır içi çağrılmalı: iki kez çağırmak rota/replan
        # durumunu bozup no_route spam'ine ve yasak yola dönüşe yol açıyor.
        # Durak manevrası KASITLI bir rota-dışı çıkıntı (cebe yanaşma); offroute bekçisi
        # bunu "rotadan saptı" sanıp cep konumundan rota kurmasın (erken dönüşe yol açıyordu).
        # Dönüş-kısıtı replan'i (yukarıdaki do_replan) durakta AÇIK bırakılır — orada
        # bastırmak replan'i erteleyip dönüşü bozuyordu; bu ayrı ve zararsız.
        _res = self._offroute_watchdog(
            pos, wp_state,
            bool(mission_dec.park_mode) or bool(mission_dec.durak_active)
            or self._durak_phase != "idle")
        if _res is not None:
            wp_state, mission_dec = _res
        self._update_turn_state(wp_state)

        steer = float(wp_state.steering_ref)
        _src = "wp"
        if self._turn_active:
            _arc_steer = self._turn_arc_steering(pos)
            if _arc_steer is not None:
                steer = float(_arc_steer)
                _src = "halka" if self._turn_is_roundabout else "yay"
        _steer_pre = steer
        base_speed = float(wp_state.speed_limit_ratio) * float(mission_dec.speed_cap_ratio)
        _dist = float(wp_state.distance_to_wp_m)
        self._last_turn_dist_m = _dist
        steer, turn_speed_mul = self._apply_turn_permissions(
            steer, _dist, current_wp=wp_state.current_wp
        )

        # Durum logu: konum/yön ve direksiyonun katman katman izi
        # (steer + = SAĞ; kaynak wp/yay/halka -> tabela kısıtı -> yayınlanan değer).
        _x = (pos.lon - self._datum_lon_deg) * self._m_per_deg_lon
        _y = (pos.lat - self._datum_lat_deg) * self._m_per_deg_lat
        _perm = "-" if self._turn_perm is None else ",".join(
            k for k in ("left", "straight", "right") if not bool(self._turn_perm.get(k, True))
        ) or "serbest"
        self.get_logger().info(
            f"KONUM x={_x:+.1f} y={_y:+.1f} yön={self._heading_deg:+.0f}° | "
            f"wp[{int(wp_state.wp_index)}] d={float(wp_state.distance_to_wp_m):.1f}m "
            f"b_err={float(wp_state.bearing_error_deg):+.0f}° | "
            f"steer {_src}={_steer_pre:+.2f} -> kısıt({_perm})={steer:+.2f} | "
            f"dönüş={'SAĞ' if self._turn_is_right else 'SOL'}:{self._turn_active} "
            f"rota_oturmadi={self._route_unstable()}",
            throttle_duration_sec=0.5,
        )
        base_speed *= float(turn_speed_mul)
        speed = self._apply_gps_timeout(base_speed)

        # Durak cebi manevrası: durak noktasına varılınca mission_manager durak_active
        # bildirir; manevra steer/hızı normal referansı EZER (maneuver_active ile
        # vehicle_controller MANEUVER modu şeridi bastırır). Dönüş önceliğini de bırak.
        #
        # ÖNEMLİ (durak_2 sola-dönülmez kavşağı): manevra bir kez BAŞLADIYSA
        # (durak_phase != idle) durak_active sonradan False olsa bile TAMAMLANANA kadar
        # sürer. O kavşakta sola-dönülmez replan'i başarılı olunca YENİ bir MissionManager
        # kuruyor ve onun durak_active'i False; bu replan yeni rotayı kurmak için gerekli,
        # manevrayı iptal etmek için değil. Ayrıştırma: manevra kendi state'iyle
        # tamamlanır, replan arka planda yeni rotayı üretir, manevra bitince araç yeni
        # (replan'lı) rotayı normal izler.
        durak_running = self._durak_phase != "idle"
        if bool(mission_dec.durak_active) or durak_running:
            if not durak_running:
                # Henüz başlamadı: levhayı (durak waypoint) en yakın geçtikten DURAK_PAST_M
                # sonra manevrayı aç (levhayı ~1.5 m geç). En yakın yaklaşımı izle.
                wp = wp_state.current_wp
                if wp is not None:
                    _wx = (float(wp.lon) - self._datum_lon_deg) * self._m_per_deg_lon
                    _wy = (float(wp.lat) - self._datum_lat_deg) * self._m_per_deg_lat
                    _d_wp = math.hypot(_x - _wx, _y - _wy)
                else:
                    _d_wp = 0.0
                if not self._durak_engaged:
                    self._durak_engaged = True
                    self._durak_min_wp_d = _d_wp
                self._durak_min_wp_d = min(self._durak_min_wp_d, _d_wp)
                if _d_wp > self._durak_min_wp_d + DURAK_PAST_M:
                    durak_running = True   # levha geçildi: bu tik manevrayı başlat
                else:
                    self._maneuver_active = False   # levha henüz geçilmedi: normal sür
            if durak_running:
                d_steer, d_speed, d_done = self._durak_step()
                if d_done:
                    self._manager.notify_durak_completed()
                    self._maneuver_active = False
                    self._durak_engaged = False
                    self._durak_min_wp_d = float("inf")
                    wp_state, mission_dec = self._skip_passed_waypoints_after_durak(pos)
                    self._track_restriction_junction(pos, wp_state)
                    self._update_turn_state(wp_state)
                    steer = float(wp_state.steering_ref)
                    if self._turn_active:
                        _arc_steer = self._turn_arc_steering(pos)
                        if _arc_steer is not None:
                            steer = float(_arc_steer)
                    steer, _mul = self._apply_turn_permissions(
                        steer, float(wp_state.distance_to_wp_m), current_wp=wp_state.current_wp
                    )
                    speed = self._apply_gps_timeout(
                        float(wp_state.speed_limit_ratio) * float(mission_dec.speed_cap_ratio) * float(_mul)
                    )
                else:
                    steer = float(d_steer)
                    speed = float(d_speed)
                    self._maneuver_active = True
                    self._turn_active = False
        else:
            self._maneuver_active = False
            self._durak_engaged = False
            self._durak_min_wp_d = float("inf")

        self._last_steering = steer
        self._last_speed = speed
        self._last_task = str(wp_state.current_task or "")

        self._publish(steer, speed, self._last_task, bool(wp_state.arrived),
                      mission_dec.park_mode, mission_dec.park_remaining_s)

    def _gps_age_s(self) -> float:
        if not math.isfinite(self._gps_stamp):
            return float("inf")
        return self._now_s() - self._gps_stamp

    def _apply_gps_timeout(self, base_speed: float) -> float:
        # LOKALİZASYON tazeliği = GPS veya final_odom'un TAZE olanı. Kontrol artık
        # odom'dan da sürülüyor; GPS bir an kesilse de odom canlıysa yavaşlatma.
        gps_age = self._gps_age_s()
        odom_age = (self._now_s() - self._final_odom_stamp
                    if math.isfinite(self._final_odom_stamp) else float("inf"))
        age = min(gps_age, odom_age)
        if age < GPS_TIMEOUT_SLOW_S:
            return base_speed
        if age < GPS_TIMEOUT_STOP_S:
            return base_speed * 0.5
        excess = age - GPS_TIMEOUT_STOP_S
        return max(0.0, base_speed - excess * SPEED_DECAY_PER_SEC)

    def _tick_timeout(self) -> None:
        # GPS ve odom kesilirse son değerleri yayınlamayı sürdür (controller tarafında stabil kalır).
        # Lokalizasyon canlıyken susmalı: yoksa buradaki arrived/park_mode değerleri _gps_cb/_final_odom_cb
        # ile 5 Hz'de çakışıp park modunu titretiyor ve ParkingLogic her sahte moda-girişte
        # resetlenip park ilerleyemiyor.
        if self._manager is None:
            return
        gps_age = self._gps_age_s()
        odom_age = (
            self._now_s() - self._final_odom_stamp
            if math.isfinite(self._final_odom_stamp)
            else float("inf")
        )
        if min(gps_age, odom_age) < 1.0:
            return
        self._publish(self._last_steering, self._last_speed, self._last_task,
                      self._last_arrived, self._last_park_mode, self._last_park_remaining)

    def _skip_passed_waypoints_after_durak(self, pos: GpsPosition):
        """
        Durak cebi manevrası (~10-12 m) tamamlandığında araç, durak sonrasındaki
        yakın ara rota waypoint'lerini (örn. durak_2 sonrası nid=46/47) çoktan
        geçmiş olabilir. WaypointManager'ın pass_by yarıçapını (6 m) aşan bu
        geride kalmış ara noktalar atlanmazsa araç arkadaki wp'ye kilitlenip
        off-route replan'e düşer. Görev noktaları (STOP/PICKUP/DROPOFF/PARK/
        PARK_ENTRY) asla atlanmaz.
        """
        protected_tasks = {"stop", "pickup", "dropoff", "park", "park_entry"}
        wp_state, mission_dec = self._manager.update(pos, now_s=self._now_s())
        skipped = 0
        for _ in range(4):
            cur = wp_state.current_wp
            if cur is None or wp_state.mission_complete:
                break
            if str(cur.task).lower() in protected_tasks:
                break
            dist = float(wp_state.distance_to_wp_m)
            b_err = abs(float(wp_state.bearing_error_deg))
            if dist <= DURAK_POST_SKIP_MAX_M and b_err >= DURAK_POST_SKIP_BEHIND_DEG:
                self.get_logger().info(
                    f"DURAK çıkışı: geride kalan ara wp[{wp_state.wp_index}] '{cur.name}' "
                    f"atlandı (d={dist:.1f}m, b_err={wp_state.bearing_error_deg:+.0f}°)"
                )
                self._manager.wp.advance()
                skipped += 1
                wp_state, mission_dec = self._manager.update(pos, now_s=self._now_s())
            else:
                break
        if skipped > 0:
            self._min_dist_wp_idx = -1
            self._min_dist_to_wp = float("inf")
        return wp_state, mission_dec

    def _durak_step(self) -> tuple[float, float, bool]:
        """Durak cebi manevrası. (steer_oranı[+=SAĞ], hız_oranı, tamamlandı) döner.

        giris:     sağa kır — giriş yönüne göre DURAK_TURN_DEG kadar sağa dönene dek
        duzel_in:  sola karşı-kır — yön giriş yönüne geri gelene dek (cebe paralel, sağa ötelenmiş)
        bekle:     dur (hız 0), DURAK_HOLD_S kadar
        cikis:     sola kır — DURAK_EXIT_TURN_DEG kadar sola (burun şeride) dönünce -> tamam;
                   son hizalanmayı şerit takibi yapar (sağa savuran duzel_out fazı yok).
        """
        def _ang(a: float) -> float:
            return ((a + 180.0) % 360.0) - 180.0

        if self._durak_phase == "idle":
            self._durak_phase = "giris"
            self._durak_entry_heading = float(self._heading_deg)
            self.get_logger().warn("DURAK: cebe yanaşma başladı (sağa)")

        # + = giriş yönüne göre SAĞA (saat yönü) dönülen açı
        delta = _ang(float(self._heading_deg) - self._durak_entry_heading)

        # Faz geçişleri (yön/zaman eşikleri). Her tik en fazla bir faz ilerler; geçiş
        # sonrası komut YENİ faza göre üretilir (geçiş tikinde ters kırışı geciktirmez).
        done = False
        if self._durak_phase == "giris" and delta >= DURAK_TURN_DEG:
            self._durak_phase = "duzel_in"
        elif self._durak_phase == "duzel_in" and delta <= DURAK_ALIGN_TOL_DEG:
            self._durak_phase = "bekle"
            self._durak_hold_until = self._now_s() + DURAK_HOLD_S
            self.get_logger().warn("DURAK: cepte bekleniyor")
        elif self._durak_phase == "bekle" and self._now_s() >= self._durak_hold_until:
            self._durak_phase = "cikis"
            self.get_logger().warn("DURAK: şeride dönülüyor")
        elif self._durak_phase == "cikis" and delta <= -DURAK_EXIT_TURN_DEG:
            # Burun şeride kırıldı: manevrayı bırak, son hizalanmayı şerit takibi yapsın.
            self._durak_phase = "idle"
            done = True
            self.get_logger().warn("DURAK: manevra tamamlandı, şerit takibine bırakıldı")

        # Faz -> komut (steer + = SAĞA)
        if done or self._durak_phase == "idle":
            return 0.0, DURAK_CRAWL_RATIO, done
        if self._durak_phase == "giris":
            return DURAK_STEER, DURAK_CRAWL_RATIO, False
        if self._durak_phase == "duzel_in":
            return -DURAK_STEER, DURAK_CRAWL_RATIO, False
        if self._durak_phase == "bekle":
            return 0.0, 0.0, False
        # cikis
        return -DURAK_STEER, DURAK_CRAWL_RATIO, False

    def _publish(self, steer: float, speed: float, task: str, arrived: bool, park_mode: bool, park_remaining_s: float) -> None:
        self._last_arrived = bool(arrived)
        self._last_park_mode = bool(park_mode)
        self._last_park_remaining = float(park_remaining_s)
        self._pub_steer.publish(Float32(data=float(steer)))
        self._pub_speed.publish(Float32(data=float(speed)))
        self._pub_task.publish(String(data=str(task)))
        self._pub_arrived.publish(Bool(data=bool(arrived)))
        self._pub_park_mode.publish(Bool(data=bool(park_mode)))
        self._pub_park_remaining.publish(Float32(data=float(park_remaining_s)))
        # Viraj (suppress_priority) iken turn_active YAYINLANMAZ: LANE önceliği korunur,
        # yay sadece şerit düşünce PLAN steering_ref'i olarak devrede.
        self._pub_turn_active.publish(
            Bool(data=bool(self._turn_active and not self._turn_suppress_priority)))
        self._pub_maneuver.publish(Bool(data=bool(self._maneuver_active)))


def main(args=None):
    rclpy.init(args=args)
    node = MissionPlanningNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

