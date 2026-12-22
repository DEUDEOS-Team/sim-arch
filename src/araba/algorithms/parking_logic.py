"""
parking_logic.py
----------------
Park etme manevrasını yöneten durum makinesi.

GeoJSON ile araç park alanına geldikten sonra yan yana slotlar görülebilir; her slot
tabela ile ayrılır: **park yeri** (`SignClass.PARKING_AREA`) veya **park yasak**
(`SignClass.NO_PARKING`). Sadece ``parking_allowed=True`` olan adaylar seçilir;
``False`` olanlar (yasak tabela) asla manevra hedefi olmaz. ``None`` (tabela bilgisi
yok) güvenli tarafta parka kalkılmaz.

Görüntü modeli slot kutusu + tabela sınıfını birleştirip ``ParkingDetection.parking_allowed``
alanını doldurmalıdır; ROS tarafında ``perception_fusion.parking_detections_from_signs``
ile yalnızca tabela tespitleri de aday listesine dönüştürülebilir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


# Sim kamerasıyla eşleştirildi (URDF: 1280x720, HFOV 1.2113 -> fx≈917.4, z=0.948).
# Eski değerler (640x480, fx=320) mesafeyi ~3 kat yanlış kestiriyordu; faz eşikleri
# hiç tetiklenmedi ve araç cep sırası boyunca tabela kovaladı.
# Bunlar yalnızca stereo/lidar mesafesi yokken kullanılan yedek kestirimlerdir.
CAMERA_HEIGHT_M = 0.948
CAMERA_FOCAL_PX = 917.4
PRINCIPAL_POINT_Y_PX = 360.0   # 720 / 2
IMAGE_WIDTH_PX = 1280
# Park tabelası panel yüksekliği (park_yeri/model.sdf: 0.80 x 0.80 m, direk üstünde
# z=1.8..2.6 m -> kamera ufkunun üstünde olduğu için y2-360<=0 hep None veriyordu).
SIGN_PANEL_HEIGHT_M = 0.80
SIGN_MIN_BBOX_H_PX = 12.0
# Kamera ön tampondan 1.2724 m geride (URDF cam_sensor x=-1.2724). Pinhole mesafe
# kameradan ölçülür; LiDAR direğiyle aynı çerçevede (ön tampondan) olması için düşülür.
CAMERA_BUMPER_OFFSET_M = 1.27
# Tabela yakında üst kenardan kırpılınca (y1 <= 8 px) bbox_h küçülür ve pinhole
# mesafeyi sahte şekilde büyütür; kare (0.80x0.80 m) tabelada kırpılmayan genişlik kullanılır.
SIGN_CLIP_TOP_PX = 8.0

MIN_CONFIDENCE = 0.40
APPROACH_TRIGGER_M = 22.0
ALIGN_TRIGGER_M = 5.0
# Manevranın "park edildi" sayıldığı tabelaya mesafe (ön tampondan). 2.5 m'de
# araç gövdesi (2.6 m) cebin içinde kalır ve tabelaya çarpmaz.
MANEUVER_TRIGGER_M = 2.5

LATERAL_OK_M = 0.35
LATERAL_GAIN = 1.50
# Bakış açısı tabanlı direksiyon: alpha = atan2(-lat, dist) = atan2(du, fx) —
# mesafe gürültüsünden bağımsız, 15 m'de tam kilide vurup tabelayı görüşten çıkarmaz.
PARK_ANGLE_GAIN = 1.80
PARK_MAX_STEER = 0.65

SPEED_APPROACH = 0.40
SPEED_ALIGN = 0.25
SPEED_MANEUVER = 0.18
SPEED_SEARCH = 0.20

SEARCH_STEER_AMPL = 0.20
SEARCH_TOGGLE_FRAMES = 25

PARK_CONFIRM_FRAMES = 15

# Hedef kilidi: seçilen slot tabelası kareler arası bbox merkez yakınlığıyla takip
# edilir; kilit varken daha "iyi" görünen başka tabelaya atlanmaz (cep sırasında
# tabela kovalamayı keser). Kilit LOCK_MISS_FRAMES kare eşleşmezse bırakılır.
LOCK_MATCH_PX = 200.0
LOCK_MISS_FRAMES = 10


class ParkType:
    PERPENDICULAR = "dik"
    PARALLEL = "paralel"


class ParkPhase:
    WAITING = "bekleme"
    APPROACHING = "yaklasma"
    ALIGNING = "konumlanma"
    MANEUVERING = "manevra"
    PARKED = "park_edildi"


@dataclass
class ParkingDetection:
    bbox_px: tuple[float, float, float, float]
    confidence: float
    park_type: str = ParkType.PERPENDICULAR
    # True: park yeri tabelası / izinli slot; False: park yasak tabelası; None: belirsiz → kullanılmaz
    parking_allowed: bool | None = None
    # Stereo/lidar mesafesi (m) — varsa bbox tabanlı kestirime tercih edilir
    estimated_distance_m: Optional[float] = None


@dataclass
class ParkState:
    phase: str = ParkPhase.WAITING
    steering: float = 0.0
    speed_ratio: float = 0.0
    reverse: bool = False
    distance_m: Optional[float] = None
    lateral_m: Optional[float] = None
    complete: bool = False
    reason: str = ""
    # Uygun (izinli) aday yokken yalnızca park yasak / belirsiz tespit varsa True olabilir
    no_eligible_spot: bool = False


class ParkingLogic:
    def __init__(self):
        self._phase: str = ParkPhase.WAITING
        self._park_confirm: int = 0
        self._search_frames: int = 0
        self._lock_center: Optional[tuple[float, float]] = None
        self._lock_miss: int = 0
        self._last_dist: Optional[float] = None

    @staticmethod
    def _bbox_center(d: ParkingDetection) -> tuple[float, float]:
        x1, y1, x2, y2 = d.bbox_px
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _select_spot(self, eligible: list[ParkingDetection]) -> ParkingDetection:
        """
        Hedef kilidi: kilitli slot varsa kareler arası en yakın bbox ile takip et;
        yoksa en yakın (mesafesi bilinen) ya da görüntüde en alttaki adayı seç.
        Her karede "en iyi" adaya atlamak cep sırasında slot değiştirtiyordu.
        """
        if self._lock_center is not None:
            lx, ly = self._lock_center

            def _cd(d: ParkingDetection) -> float:
                cx, cy = self._bbox_center(d)
                return ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5

            cand = min(eligible, key=_cd)
            if _cd(cand) <= LOCK_MATCH_PX:
                self._lock_miss = 0
                self._lock_center = self._bbox_center(cand)
                return cand
            self._lock_miss += 1
            if self._lock_miss <= LOCK_MISS_FRAMES:
                # Kilitli hedef bu karede eşleşmedi: rastgele başka slota atlama,
                # mevcut en yakın adayı geçici olarak kullan ama kilidi kaydırma.
                return cand
            self._lock_center = None
            self._lock_miss = 0

        with_dist = [d for d in eligible if d.estimated_distance_m is not None]
        spot = (
            min(with_dist, key=lambda d: float(d.estimated_distance_m))
            if with_dist
            else max(eligible, key=lambda d: d.bbox_px[3])
        )
        self._lock_center = self._bbox_center(spot)
        self._lock_miss = 0
        return spot

    def update(self, detections: list[ParkingDetection]) -> ParkState:
        valid = [d for d in detections if d.confidence >= MIN_CONFIDENCE]
        eligible = [d for d in valid if d.parking_allowed is True]
        if not eligible:
            return self._no_eligible_spot(valid)

        # Uygun aday görünmeye başladı: arama sayacını sıfırla
        self._search_frames = 0

        spot = self._select_spot(eligible)
        dist = self._estimate_distance(spot)
        if dist is not None:
            self._last_dist = dist
        lateral = self._estimate_lateral(spot, dist) if dist is not None else None

        return self._transition(dist, lateral)

    def notify_parked(self) -> None:
        self._reset()

    def _transition(self, dist: Optional[float], lateral: Optional[float]) -> ParkState:
        # Mesafe bilinmiyorsa ASLA "park tamamlandı"ya düşme: aşağıdaki faz bloklarının
        # hiçbiri return etmeyip en sona (PARKED, complete=True) düşerdi ve araç park
        # modundan çıkıp levhaya doğru serbest sürerdi. Mesafe yokken yavaşça ara.
        if dist is None and self._phase != ParkPhase.PARKED:
            return ParkState(
                phase=self._phase,
                steering=0.0,
                speed_ratio=SPEED_SEARCH,
                distance_m=None,
                reason="park tabelası mesafesi yok (LiDAR direği bekleniyor): yavaş arıyor",
            )

        if self._phase == ParkPhase.WAITING:
            if dist is not None and dist <= APPROACH_TRIGGER_M:
                self._phase = ParkPhase.APPROACHING
            else:
                return ParkState(
                    phase=ParkPhase.WAITING,
                    steering=self._lateral_steering(lateral, dist),
                    speed_ratio=SPEED_APPROACH,
                    distance_m=dist,
                    lateral_m=lateral,
                    reason=f"park yeri uzakta ({dist:.1f}m > {APPROACH_TRIGGER_M:.0f}m): yaklaşılıyor",
                )

        if self._phase == ParkPhase.APPROACHING:
            if dist is not None and dist <= ALIGN_TRIGGER_M:
                self._phase = ParkPhase.ALIGNING
            else:
                return ParkState(
                    phase=self._phase,
                    steering=self._lateral_steering(lateral, dist),
                    speed_ratio=SPEED_APPROACH,
                    distance_m=dist,
                    lateral_m=lateral,
                    reason=f"park yerine yaklaşılıyor, mesafe={dist:.1f}m" if dist is not None else "yaklaşılıyor",
                )

        if self._phase == ParkPhase.ALIGNING:
            if dist is not None and dist <= MANEUVER_TRIGGER_M:
                self._phase = ParkPhase.MANEUVERING
            elif lateral is not None and abs(lateral) < LATERAL_OK_M:
                self._phase = ParkPhase.MANEUVERING
            else:
                return ParkState(
                    phase=self._phase,
                    steering=self._lateral_steering(lateral, dist),
                    speed_ratio=SPEED_ALIGN,
                    distance_m=dist,
                    lateral_m=lateral,
                    reason="hizalanıyor",
                )

        if self._phase == ParkPhase.MANEUVERING:
            state = self._maneuver_dik(dist, lateral)
            if state.complete:
                self._phase = ParkPhase.PARKED
            return state

        return ParkState(
            phase=ParkPhase.PARKED,
            steering=0.0,
            speed_ratio=0.0,
            complete=True,
            distance_m=dist,
            reason="park tamamlandı",
        )

    def _maneuver_dik(self, dist: Optional[float], lateral: Optional[float]) -> ParkState:
        if dist is None or dist > MANEUVER_TRIGGER_M:
            self._park_confirm = 0
            return ParkState(
                phase=ParkPhase.MANEUVERING,
                steering=self._lateral_steering(lateral, dist),
                speed_ratio=SPEED_MANEUVER,
                reverse=False,
                distance_m=dist,
                lateral_m=lateral,
                reason=f"dik park: cebe giriyor (d={dist:.1f}m)" if dist is not None else "dik park: cebe giriyor",
            )

        self._park_confirm += 1
        if self._park_confirm >= PARK_CONFIRM_FRAMES:
            return ParkState(
                phase=ParkPhase.MANEUVERING,
                steering=0.0,
                speed_ratio=0.0,
                reverse=False,
                distance_m=dist,
                complete=True,
                reason="dik park tamamlandı",
            )

        return ParkState(
            phase=ParkPhase.MANEUVERING,
            steering=0.0,
            speed_ratio=0.0,
            reverse=False,
            distance_m=dist,
            reason=f"park yerine konumlanıyor ({self._park_confirm}/{PARK_CONFIRM_FRAMES})",
        )

    def _lateral_steering(self, lateral: Optional[float], dist: Optional[float] = None) -> float:
        if lateral is None:
            return 0.0
        if dist is not None and dist > 0.0:
            alpha = math.atan2(-lateral, max(1.0, float(dist)))
            return max(-PARK_MAX_STEER, min(PARK_MAX_STEER, alpha * PARK_ANGLE_GAIN))
        return max(-PARK_MAX_STEER, min(PARK_MAX_STEER, -lateral * LATERAL_GAIN))

    def _estimate_distance(self, det: ParkingDetection) -> Optional[float]:
        # Stereo/lidar mesafesi güvenilirdir (zaten ön tampondan); pinhole kestirim yedek.
        if det.estimated_distance_m is not None and 0.0 < float(det.estimated_distance_m) <= 50.0:
            return float(det.estimated_distance_m)
        x1, y1, x2, y2 = det.bbox_px
        bbox_h = float(y2) - float(y1)
        bbox_w = float(x2) - float(x1)
        # Kare (0.80x0.80 m) panel üst kenardan kırpıldığında (y1 <= 8 px) bbox_h
        # yapay olarak küçülür ve mesafeyi büyütür — o durumda kırpılmayan bbox_w kullan.
        if float(y1) <= SIGN_CLIP_TOP_PX and bbox_w >= SIGN_MIN_BBOX_H_PX:
            span_px = bbox_w
        else:
            span_px = max(bbox_h, bbox_w)
        if span_px >= SIGN_MIN_BBOX_H_PX:
            d_cam = SIGN_PANEL_HEIGHT_M * CAMERA_FOCAL_PX / span_px
            d_bumper = max(0.2, d_cam - CAMERA_BUMPER_OFFSET_M)
            if 0.2 <= d_bumper <= 50.0:
                return d_bumper
        dy = float(y2) - PRINCIPAL_POINT_Y_PX
        if dy <= 0:
            return None
        return max(0.2, CAMERA_HEIGHT_M * CAMERA_FOCAL_PX / dy - CAMERA_BUMPER_OFFSET_M)

    def _estimate_lateral(self, det: ParkingDetection, distance: float) -> float:
        x1, _, x2, _ = det.bbox_px
        x_center = (x1 + x2) / 2.0
        du = x_center - (IMAGE_WIDTH_PX / 2.0)
        return -(du * distance) / CAMERA_FOCAL_PX

    def _no_eligible_spot(self, valid: list[ParkingDetection]) -> ParkState:
        if self._phase == ParkPhase.PARKED:
            return ParkState(phase=ParkPhase.PARKED, complete=True, reason="park tamamlandı")
        # Manevra/durma aşamasında tabelanın dibine girilince (<= MANEUVER_TRIGGER_M + 0.6 m)
        # tabela kamera üst kenarından çıkabilir: ileri arama yapıp tabelaya ÇARPMA, durup onayla.
        if (
            self._phase in (ParkPhase.ALIGNING, ParkPhase.MANEUVERING)
            and self._last_dist is not None
            and self._last_dist <= MANEUVER_TRIGGER_M + 0.6
        ):
            self._phase = ParkPhase.MANEUVERING
            self._park_confirm += 1
            if self._park_confirm >= PARK_CONFIRM_FRAMES:
                self._phase = ParkPhase.PARKED
                return ParkState(
                    phase=ParkPhase.PARKED,
                    steering=0.0,
                    speed_ratio=0.0,
                    distance_m=self._last_dist,
                    complete=True,
                    reason="dik park tamamlandı (yakın duruş)",
                )
            return ParkState(
                phase=ParkPhase.MANEUVERING,
                steering=0.0,
                speed_ratio=0.0,
                distance_m=self._last_dist,
                reason=f"yakın duruş onaylanıyor ({self._park_confirm}/{PARK_CONFIRM_FRAMES})",
            )
        self._search_frames += 1
        if not valid:
            steer = SEARCH_STEER_AMPL if (self._search_frames // SEARCH_TOGGLE_FRAMES) % 2 == 0 else -SEARCH_STEER_AMPL
            return ParkState(
                phase=self._phase,
                steering=float(steer),
                speed_ratio=float(SPEED_SEARCH),
                reason="park yeri/tabela tespit edilmedi: yavaşça arıyor",
                no_eligible_spot=True,
            )
        forbidden = [d for d in valid if d.parking_allowed is False]
        unknown = [d for d in valid if d.parking_allowed is None]
        if forbidden and not unknown:
            return ParkState(
                phase=self._phase,
                steering=0.0,
                speed_ratio=float(SPEED_SEARCH),
                reason="park yasak tabelası: slot atlanıyor, diğer slotlar aranıyor",
                no_eligible_spot=True,
            )
        if unknown and not forbidden:
            return ParkState(
                phase=self._phase,
                steering=float(SEARCH_STEER_AMPL if (self._search_frames // SEARCH_TOGGLE_FRAMES) % 2 == 0 else -SEARCH_STEER_AMPL),
                speed_ratio=float(SPEED_SEARCH),
                reason="park tabelası sınıfı yok: izinli slot seçilemiyor, yavaşça arıyor",
                no_eligible_spot=True,
            )
        return ParkState(
            phase=self._phase,
            steering=0.0,
            speed_ratio=float(SPEED_SEARCH),
            reason="uygun park yeri (izinli) tespit edilmedi: yavaşça arıyor",
            no_eligible_spot=True,
        )

    def _reset(self) -> None:
        self._phase = ParkPhase.WAITING
        self._park_confirm = 0
        self._search_frames = 0
        self._lock_center = None
        self._lock_miss = 0
        self._last_dist = None

