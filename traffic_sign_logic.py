"""
traffic_sign_logic.py
---------------------
Tabela tanıma modelinin çıktılarını alıp, aracın davranışına
dönüşen KISITLAR üretir.

Mimari felsefe:
- Bu modül tabelaları tespit ETMİYOR. Tespit edildiği varsayılıyor.
- Bu modül doğrudan komut üretmiyor ("dur!"), KISIT üretiyor
  ("bir sonraki DUR noktasında tam dur yapılacak").
- Çıktılar waypoint_manager ve controller tarafından okunur,
  onlar kendi kararlarını bu kısıtları göz önünde bulundurarak verir.

safety_logic.py ile aynı tasarım: ROS bağımsız, saf Python, test edilebilir.
"""

from dataclasses import dataclass, field
from typing import Optional
import time


class SignClass:
    STOP = "dur tabelası"
    NO_ENTRY = "girilmez"
    PEDESTRIAN_CROSSING = "yaya gecidi"
    BUS_STOP = "durak"

    NO_RIGHT_TURN = "saga donulmez"
    NO_LEFT_TURN = "sola donulmez"
    KEEP_RIGHT = "sağdan gidiniz"
    KEEP_LEFT = "soldan gidin"
    MUST_RIGHT = "saga mecburi"
    MUST_LEFT = "sola mecburi"
    MUST_STRAIGHT = "ileri mecburi"
    STRAIGHT_OR_RIGHT = "ileri ve saga mecburi yon"
    STRAIGHT_OR_LEFT = "ileri ve sola mecburi yon"
    AHEAD_THEN_RIGHT = "ileriden saga mecburi yon"
    AHEAD_THEN_LEFT = "ileriden sola mecburi yon"
    ROUNDABOUT = "doner kavsak"
    LANE_ARRANGEMENT_H = "sol seridin sonu"
    LANE_ARRANGEMENT_I = "sag seridin sonu"
    TWO_WAY = "iki yonlu yol"

    PARKING_AREA = "park"
    NO_PARKING = "park yapilmaz"

    TRAFFIC_LIGHT_AHEAD = "isikli isaret cihazi"
    TUNNEL = "tunel"


SIGN_CLASS_ALIASES: dict[str, str] = {
    "dur tabelasi": SignClass.STOP,
    "dur tabelası": SignClass.STOP,
    "dur": SignClass.STOP,
    "stop sign": SignClass.STOP,
    "sagdan gidin": SignClass.KEEP_RIGHT,
    "sagdan gidiniz": SignClass.KEEP_RIGHT,
    "sağdan gidiniz": SignClass.KEEP_RIGHT,
    "ada etrafinda donunuz": SignClass.ROUNDABOUT,
    "ada etrafında dönünüz": SignClass.ROUNDABOUT,
    "doner kavsak": SignClass.ROUNDABOUT,
    "döner kavşak": SignClass.ROUNDABOUT,
}


def normalize_sign_class(class_name: str) -> str:
    """ASCII / farklı yazımları kanonik SignClass değerine normalize eder."""
    raw = str(class_name or "").strip().lower()
    return SIGN_CLASS_ALIASES.get(raw, raw)


IMMEDIATE_ACTION = {
    SignClass.STOP,
    SignClass.NO_ENTRY,
    SignClass.PEDESTRIAN_CROSSING,
    SignClass.BUS_STOP,
}

TURN_RESTRICTION = {
    SignClass.NO_RIGHT_TURN,
    SignClass.NO_LEFT_TURN,
    SignClass.KEEP_RIGHT,
    SignClass.KEEP_LEFT,
    SignClass.MUST_RIGHT,
    SignClass.MUST_LEFT,
    SignClass.MUST_STRAIGHT,
    SignClass.STRAIGHT_OR_RIGHT,
    SignClass.STRAIGHT_OR_LEFT,
    SignClass.AHEAD_THEN_RIGHT,
    SignClass.AHEAD_THEN_LEFT,
    SignClass.ROUNDABOUT,
    SignClass.LANE_ARRANGEMENT_H,
    SignClass.LANE_ARRANGEMENT_I,
}

PARKING_RELATED = {SignClass.PARKING_AREA, SignClass.NO_PARKING}
INFRASTRUCTURE = {SignClass.TRAFFIC_LIGHT_AHEAD, SignClass.TUNNEL, SignClass.TWO_WAY}


MIN_CONFIDENCE = 0.7
CONFIRM_FRAMES = 3
SIGN_VALIDITY_SECONDS = 5.0
STOP_TRIGGER_DISTANCE_M = 5.0
STOP_HOLD_SECONDS = 5.0
STOP_REARM_SECONDS = SIGN_VALIDITY_SECONDS
CROSSWALK_SPEED_RATIO = 0.5
TUNNEL_SPEED_RATIO = 0.7
NO_ENTRY_TRIGGER_DISTANCE_M = 8.0
NO_ENTRY_MIN_BBOX_HEIGHT_PX = 42.0
NO_ENTRY_SPEED_RATIO = 0.35
NO_ENTRY_HARD_STOP_DISTANCE_M = 3.0


@dataclass
class SignDetection:
    class_name: str
    confidence: float
    bbox_px: tuple[float, float, float, float]
    estimated_distance_m: Optional[float] = None


@dataclass
class TurnPermissions:
    left: bool = True
    straight: bool = True
    right: bool = True
    forced_direction: Optional[str] = None

    def apply_restriction(self, sign_class: str) -> None:
        if sign_class == SignClass.NO_LEFT_TURN:
            self.left = False
        elif sign_class == SignClass.NO_RIGHT_TURN:
            self.right = False
        elif sign_class == SignClass.MUST_LEFT:
            self.left, self.straight, self.right = True, False, False
            self.forced_direction = "left"
        elif sign_class == SignClass.MUST_RIGHT:
            self.left, self.straight, self.right = False, False, True
            self.forced_direction = "right"
        elif sign_class == SignClass.MUST_STRAIGHT:
            self.left, self.straight, self.right = False, True, False
            self.forced_direction = "straight"
        elif sign_class == SignClass.STRAIGHT_OR_LEFT:
            self.left, self.straight, self.right = True, True, False
        elif sign_class == SignClass.STRAIGHT_OR_RIGHT:
            self.left, self.straight, self.right = False, True, True
        elif sign_class == SignClass.AHEAD_THEN_LEFT:
            self.left, self.straight, self.right = True, False, False
            self.forced_direction = "left"
        elif sign_class == SignClass.AHEAD_THEN_RIGHT:
            self.left, self.straight, self.right = False, False, True
            self.forced_direction = "right"
        elif sign_class == SignClass.KEEP_LEFT:
            self.forced_direction = "pass_left"
        elif sign_class == SignClass.KEEP_RIGHT:
            self.forced_direction = "pass_right"
        elif sign_class == SignClass.ROUNDABOUT:
            self.forced_direction = "roundabout"
        elif sign_class == SignClass.LANE_ARRANGEMENT_H:
            self.forced_direction = "pass_right"
        elif sign_class == SignClass.LANE_ARRANGEMENT_I:
            self.forced_direction = "pass_left"


@dataclass
class TrafficSignState:
    must_stop_soon: bool = False
    speed_cap_ratio: float = 1.0
    turn_permissions: TurnPermissions = field(default_factory=TurnPermissions)
    traffic_light_expected: bool = False
    approaching_tunnel: bool = False
    current_area_is_parking: bool = False
    current_area_no_parking: bool = False
    # İki yönlü yol: karşıdan gelen trafik olabilir
    two_way_road: bool = False
    # Girilmez: bu yola girilmemeli → planlayıcıya alternatif rota sinyali
    entry_blocked: bool = False
    active_signs: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class _SignMemory:
    class_name: str
    frames_seen: int
    last_seen_time: float
    last_distance_m: Optional[float]
    confirmed: bool
    last_bbox_px: Optional[tuple[float, float, float, float]] = None


class TrafficSignLogic:
    def __init__(self):
        self._memories: dict[str, _SignMemory] = {}
        self._pending_stop: bool = False
        self._stop_started_at: Optional[float] = None
        self._stop_cooldown_until: Optional[float] = None
        self._pending_turn_restrictions: TurnPermissions = TurnPermissions()

    def reset(self) -> None:
        self._memories.clear()
        self._pending_stop = False
        self._stop_started_at = None
        self._stop_cooldown_until = None
        self._pending_turn_restrictions = TurnPermissions()

    def update(self, detections: list[SignDetection], now: Optional[float] = None) -> TrafficSignState:
        if now is None:
            now = time.monotonic()

        detections = [d for d in detections if d.confidence >= MIN_CONFIDENCE]
        self._update_memory(detections, now)
        self._forget_expired(now)
        active = [m for m in self._memories.values() if m.confirmed]
        return self._build_state(active, now)

    def notify_intersection_passed(self) -> None:
        self._pending_turn_restrictions = TurnPermissions()
        for cls in list(self._memories.keys()):
            if cls in TURN_RESTRICTION:
                del self._memories[cls]

    def notify_stop_completed(self, now: Optional[float] = None) -> None:
        if now is None:
            now = time.monotonic()
        self._pending_stop = False
        self._stop_started_at = None
        self._stop_cooldown_until = now + STOP_REARM_SECONDS
        self._memories.pop(SignClass.STOP, None)

    def _update_memory(self, detections: list[SignDetection], now: float) -> None:
        # Aynı karedeki yinelenen tespitleri sınıf başına tek gözlemde birleştir;
        # böylece tek karede çoklu kutu CONFIRM_FRAMES eşiğini atlayamaz.
        per_cls: dict[str, tuple[Optional[float], Optional[tuple[float, float, float, float]]]] = {}
        for det in detections:
            cls_name = normalize_sign_class(det.class_name)
            bbox_px = (
                (
                    float(det.bbox_px[0]),
                    float(det.bbox_px[1]),
                    float(det.bbox_px[2]),
                    float(det.bbox_px[3]),
                )
                if det.bbox_px is not None and len(det.bbox_px) >= 4
                else None
            )
            dist = float(det.estimated_distance_m) if det.estimated_distance_m is not None else None
            prev = per_cls.get(cls_name)
            if prev is None:
                per_cls[cls_name] = (dist, bbox_px)
            else:
                prev_dist, prev_bbox = prev
                if dist is None:
                    frame_min_dist = prev_dist
                elif prev_dist is None:
                    frame_min_dist = dist
                else:
                    frame_min_dist = min(prev_dist, dist)
                if bbox_px is None:
                    frame_bbox = prev_bbox
                elif prev_bbox is None:
                    frame_bbox = bbox_px
                else:
                    prev_h = prev_bbox[3] - prev_bbox[1]
                    cur_h = bbox_px[3] - bbox_px[1]
                    frame_bbox = bbox_px if cur_h > prev_h else prev_bbox
                per_cls[cls_name] = (frame_min_dist, frame_bbox)

        for cls_name, (frame_min_dist, frame_bbox) in per_cls.items():
            mem = self._memories.get(cls_name)
            if mem is None:
                self._memories[cls_name] = _SignMemory(
                    class_name=cls_name,
                    frames_seen=1,
                    last_seen_time=now,
                    last_distance_m=frame_min_dist,
                    confirmed=(CONFIRM_FRAMES <= 1),
                    last_bbox_px=frame_bbox,
                )
            else:
                mem.frames_seen += 1
                mem.last_seen_time = now
                if frame_bbox is not None:
                    mem.last_bbox_px = frame_bbox
                if frame_min_dist is not None:
                    mem.last_distance_m = frame_min_dist
                if mem.frames_seen >= CONFIRM_FRAMES:
                    mem.confirmed = True

    def _forget_expired(self, now: float) -> None:
        expired = [
            cls for cls, mem in self._memories.items()
            if (now - mem.last_seen_time) > SIGN_VALIDITY_SECONDS
        ]
        for cls in expired:
            del self._memories[cls]

    def _build_state(self, active_memories: list[_SignMemory], now: float) -> TrafficSignState:
        state = TrafficSignState()
        # turn_permissions fonksiyon sonunda _pending_turn_restrictions'ın kopyasıyla doldurulur.
        # Döngü içinde apply_restriction() doğrudan _pending_turn_restrictions'ı mutate eder.
        active_classes = {m.class_name for m in active_memories}

        for mem in active_memories:
            cls = mem.class_name
            state.active_signs.append(cls)

            if cls == SignClass.STOP:
                if self._stop_cooldown_until is not None and now < self._stop_cooldown_until:
                    self._stop_cooldown_until = max(self._stop_cooldown_until, now + STOP_REARM_SECONDS)
                    state.reasons.append("STOP cooldown active")
                    continue

                if mem.last_distance_m is None or mem.last_distance_m <= STOP_TRIGGER_DISTANCE_M:
                    if not self._pending_stop:
                        self._pending_stop = True
                        self._stop_started_at = None

                if self._pending_stop:
                    if self._stop_started_at is None:
                        self._stop_started_at = now
                    elapsed = now - self._stop_started_at
                    if elapsed < STOP_HOLD_SECONDS:
                        state.must_stop_soon = True
                        state.reasons.append(f"STOP hold {elapsed:.1f}/{STOP_HOLD_SECONDS:.1f}s")
                    else:
                        self._pending_stop = False
                        self._stop_started_at = None
                        self._stop_cooldown_until = now + STOP_REARM_SECONDS
                        state.reasons.append("STOP completed, entering cooldown")

            elif cls == SignClass.NO_ENTRY:
                if SignClass.ROUNDABOUT in active_classes or SignClass.KEEP_RIGHT in active_classes:
                    state.reasons.append("NO_ENTRY ignored: roundabout/keep_right active")
                    continue
                if mem.last_distance_m is not None:
                    if float(mem.last_distance_m) > NO_ENTRY_TRIGGER_DISTANCE_M:
                        state.reasons.append("NO_ENTRY distant: ignored")
                        continue
                else:
                    bbox_h = (
                        (float(mem.last_bbox_px[3]) - float(mem.last_bbox_px[1]))
                        if mem.last_bbox_px
                        else 0.0
                    )
                    if bbox_h < NO_ENTRY_MIN_BBOX_HEIGHT_PX:
                        state.reasons.append("NO_ENTRY small/distant bbox: ignored")
                        continue
                state.entry_blocked = True
                state.speed_cap_ratio = min(state.speed_cap_ratio, NO_ENTRY_SPEED_RATIO)
                if mem.last_distance_m is not None and float(mem.last_distance_m) <= NO_ENTRY_HARD_STOP_DISTANCE_M:
                    state.must_stop_soon = True
                    state.reasons.append("NO_ENTRY close: hard stop")
                else:
                    state.reasons.append("NO_ENTRY: route replanning needed")

            elif cls == SignClass.PEDESTRIAN_CROSSING:
                state.speed_cap_ratio = min(state.speed_cap_ratio, CROSSWALK_SPEED_RATIO)
                state.reasons.append("pedestrian crossing ahead")

            elif cls == SignClass.BUS_STOP:
                state.speed_cap_ratio = min(state.speed_cap_ratio, 0.4)
                state.reasons.append("bus stop: slow down")

            elif cls in TURN_RESTRICTION:
                self._pending_turn_restrictions.apply_restriction(cls)
                state.reasons.append(f"turn restriction: {cls}")

            elif cls == SignClass.PARKING_AREA:
                state.current_area_is_parking = True
            elif cls == SignClass.NO_PARKING:
                state.current_area_no_parking = True

            elif cls == SignClass.TRAFFIC_LIGHT_AHEAD:
                state.traffic_light_expected = True
                state.reasons.append("traffic light ahead, activate light detection")

            elif cls == SignClass.TUNNEL:
                state.approaching_tunnel = True
                state.speed_cap_ratio = min(state.speed_cap_ratio, TUNNEL_SPEED_RATIO)
                state.reasons.append("tunnel ahead, perception may degrade")

            elif cls == SignClass.TWO_WAY:
                state.two_way_road = True
                state.speed_cap_ratio = min(state.speed_cap_ratio, 0.6)
                state.reasons.append("two-way road: oncoming traffic possible")

        state.turn_permissions = TurnPermissions(
            left=self._pending_turn_restrictions.left,
            straight=self._pending_turn_restrictions.straight,
            right=self._pending_turn_restrictions.right,
            forced_direction=self._pending_turn_restrictions.forced_direction,
        )
        return state

