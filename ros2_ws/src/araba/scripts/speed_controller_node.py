#!/usr/bin/env python3
"""
speed_controller_node.py
-------------------------
Algılama pipeline'ından gelen trafik ışığı, tabela ve engel durumlarını
okuyup DecisionArbiter ile birleştirerek aracın HIZINI kontrol eder.

Kullanıcı direksiyonu (angular.z) kontrol eder — bu node SADECE hıza karışır.
Acil durumda hem hız hem direksiyon sıfırlanır.

Mimari:
  autonomous_control (veya teleop) → /cmd_vel_raw ──┐
  perception_pipeline → /perception/* ──────────────┤→ SpeedController → /cmd_vel → Gazebo
                                                    │
  (steering korunur, üstten gelen hız sınırlanır)   │

Bu dosya SADECE altyapıdır — ROS iletişimi ve karar birleştirme.
Algoritma mantığı logic modüllerinde ve DecisionArbiter'dadır.
"""

import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String
import time
import math

from decision_arbiter import DecisionArbiter, Candidate, LaneBounds, ReasonCode

# ─── AYARLAR ─────────────────────────────────────────────────
MAX_SPEED        = 5.56   # m/s = 20 km/h (maksimum hız)
TARGET_CRUISE    = 3.50   # m/s = ~12.6 km/h (algoritma seyir hızı)
REV_SPEED        = 2.00   # m/s = ~7.2 km/h (manuel geri vites)
CONTROL_RATE     = 0.05   # 20 Hz kontrol döngüsü
DATA_TIMEOUT     = 1.0    # algılama verisi bu saniyeden eskiyse güvenli moda geç
SAFE_SPEED_RATIO = 0.3    # veri kesilince hızı bununla çarp
# Kısıt tabanı: ışık/tabela kısıtları hızı düşürse de ~7 km/h altına inmesin. Tam duruş
# (must_stop/acil), engel kısıtı ve zaten yavaş komut isteyen üst katman (ör. park
# manevrası) bu tabandan muaftır.
MIN_SPEED        = 1.94   # m/s ≈ 7 km/h — en yavaş seyir (tam durma değilse)
START_DELAY      = 10.0   # saniye — simülasyon başladıktan sonra bekleme süresi

# ── Eğriliğe orantılı hız ──
# MIN_SPEED tabanına yapışık dönen araç viraj sıkışınca yavaşlayamıyor, açığı kapatmak
# için direksiyona yükleniyor ve dönüşe geç kalıyordu. Artık tekerlek açısı büyüdükçe hız
# tavanı düşer ve bu tavan MIN_SPEED tabanını ezer (taban düz yolda geçerli, virajda değil).
# Direksiyon açısı: δ = atan(L·ω / v)  (Ackermann; L = dingil mesafesi)
WHEELBASE_M       = 1.675   # URDF / Ackermann eklentisi ile aynı
STEER_LIMIT_RAD   = 0.5236  # 30° — tam kilit (URDF eklem limiti = eklenti limiti)
TURN_MIN_SPEED    = 1.20    # m/s — tam kilitteki hız tavanı (~4.3 km/h)
TURN_FREE_STEER   = 0.09    # rad (~5°) — bu açının altında hız düşürülmez (düz yol)


def _curvature_speed_cap(user_linear: float, user_angular: float) -> float:
    """Tekerlek açısına göre hız tavanı. Düz yolda MAX_SPEED, tam kilitte TURN_MIN_SPEED.

    δ hıza BAĞLI DEĞİL: hızı düşürünce angular.z de aynı oranla ölçeklendiği için
    (bkz. aşağıdaki 'Direksiyonu ölçekle' bloğu) eğrilik ve dolayısıyla δ sabit
    kalır — yani bu tavan kendi kendini besleyen bir döngü yaratmaz.
    """
    if abs(user_linear) < 1e-3:
        return MAX_SPEED
    delta = abs(math.atan(WHEELBASE_M * user_angular / user_linear))
    if delta <= TURN_FREE_STEER:
        return MAX_SPEED
    t = min(1.0, (delta - TURN_FREE_STEER) / (STEER_LIMIT_RAD - TURN_FREE_STEER))
    return MAX_SPEED - (MAX_SPEED - TURN_MIN_SPEED) * t


class SpeedControllerNode(Node):
    """Algılama → Hız sınırlama düğümü."""

    def __init__(self):
        super().__init__('speed_controller_node')

        self.declare_parameter('start_delay_s', START_DELAY)
        self._start_delay = max(0.0, float(self.get_parameter('start_delay_s').value))

        # ── DecisionArbiter ──
        self._arbiter = DecisionArbiter()

        # ── Son bilinen cmd_vel (sürücü/teleop girişi) ──
        self._raw_twist = Twist()
        self._raw_cmd_time: float | None = None

        # ── Son bilinen algılama durumları ──
        self._light_speed_cap: float = 1.0
        self._light_must_stop: bool = False
        self._light_time: float = -float("inf")

        self._sign_speed_cap: float = 1.0
        self._sign_must_stop: bool = False
        self._sign_time: float = -float("inf")

        self._obs_speed_cap: float = 1.0
        self._obs_emergency: bool = False
        self._obs_behavior: str = "clear"
        self._obs_avoid_dir: str | None = None
        self._obs_time: float = -float("inf")

        # ── ROS Abonelikler ──
        self._sub_cmd = self.create_subscription(
            Twist, '/cmd_vel_raw', self._cmd_vel_callback, 10)

        self._sub_light = self.create_subscription(
            String, '/perception/traffic_light_state', self._light_callback, 10)

        self._sub_sign = self.create_subscription(
            String, '/perception/traffic_sign_state', self._sign_callback, 10)

        self._sub_obs = self.create_subscription(
            String, '/perception/obstacle_state', self._obstacle_callback, 10)

        # ── ROS Yayıncı ──
        self._pub_cmd = self.create_publisher(
            Twist, '/cmd_vel', 10)

        # ── State publish (debug) ──
        self._pub_state = self.create_publisher(
            String, '/speed_controller/state', 10)

        # ── Kontrol döngüsü ──
        self._start_time: float | None = None
        self._timer = self.create_timer(CONTROL_RATE, self._control_loop)

        self.get_logger().info(
            f'SpeedControllerNode baslatildi. '
            f'TARGET_CRUISE={TARGET_CRUISE}m/s, START_DELAY={self._start_delay}s, '
            f'{1.0/CONTROL_RATE:.0f}Hz kontrol'
        )

    def _now_s(self) -> float:
        if getattr(self, '_clock', None) is not None:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.time()

    # ═══════════════════════════════════════════════════════════════
    # Callback'ler
    # ═══════════════════════════════════════════════════════════════

    def _cmd_vel_callback(self, msg: Twist) -> None:
        self._raw_twist = msg
        self._raw_cmd_time = self._now_s()

    def _light_callback(self, msg: String) -> None:
        """Parse: color:red|must_stop:True|speed_cap:0.00|..."""
        self._light_time = self._now_s()
        data = self._parse_kv(msg.data)
        self._light_must_stop = data.get('must_stop', 'False') == 'True'
        self._light_speed_cap = float(data.get('speed_cap', '1.0'))

    def _sign_callback(self, msg: String) -> None:
        """Parse: must_stop:True|speed_cap:0.50|..."""
        self._sign_time = self._now_s()
        data = self._parse_kv(msg.data)
        self._sign_must_stop = data.get('must_stop', 'False') == 'True'
        self._sign_speed_cap = float(data.get('speed_cap', '1.0'))

    def _obstacle_callback(self, msg: String) -> None:
        """Parse: behavior:emergency_stop|emergency:True|speed_cap:0.00|..."""
        self._obs_time = self._now_s()
        data = self._parse_kv(msg.data)
        self._obs_emergency = data.get('emergency', 'False') == 'True'
        self._obs_speed_cap = float(data.get('speed_cap', '1.0'))
        self._obs_behavior = data.get('behavior', 'clear')
        self._obs_avoid_dir = data.get('avoid_dir', 'none')
        if self._obs_avoid_dir == 'none':
            self._obs_avoid_dir = None

    @staticmethod
    def _parse_kv(data: str) -> dict[str, str]:
        """key:value|key:value → dict."""
        result: dict[str, str] = {}
        if not data:
            return result
        for pair in data.split('|'):
            if ':' not in pair:
                continue
            k, v = pair.split(':', 1)
            result[k.strip()] = v.strip()
        return result

    # ═══════════════════════════════════════════════════════════════
    # Kontrol döngüsü
    # ═══════════════════════════════════════════════════════════════

    def _control_loop(self) -> None:
        now = self._now_s()

        # İlk gerçek ROS saat örneği geldiğinde başlangıç anını kilitle (use_sim_time=True uyumlu)
        if getattr(self, '_start_time', None) is None:
            if getattr(self, '_clock', None) is not None and now <= 0.0:
                self._start_time = 0.0
            else:
                self._start_time = now
        elapsed = now - self._start_time
        if elapsed < self._start_delay:
            remaining = int(self._start_delay - elapsed) + 1
            out = Twist()
            out.linear.x = 0.0
            out.angular.z = 0.0
            self._pub_cmd.publish(out)
            self.get_logger().info(
                f'Baslangic gecikmesi: {remaining}s...',
                throttle_duration_sec=2.0)
            return

        # ── Veri tazeliği kontrolü ──
        light_ok = (now - self._light_time) < DATA_TIMEOUT
        sign_ok = (now - self._sign_time) < DATA_TIMEOUT
        obs_ok = (now - self._obs_time) < DATA_TIMEOUT

        # ── Hız sınırlarını birleştir ──
        speed_caps = []
        emergency = False
        reasons: list[str] = []

        # Trafik ışığı
        if light_ok:
            speed_caps.append(self._light_speed_cap)
            if self._light_must_stop:
                emergency = True
                reasons.append('light: must_stop')
        else:
            speed_caps.append(SAFE_SPEED_RATIO)
            reasons.append('light: data timeout')

        # Trafik tabelası
        if sign_ok:
            speed_caps.append(self._sign_speed_cap)
            if self._sign_must_stop:
                emergency = True
                reasons.append('sign: must_stop')
        else:
            speed_caps.append(SAFE_SPEED_RATIO)
            reasons.append('sign: data timeout')

        # Engel
        if obs_ok:
            speed_caps.append(self._obs_speed_cap)
            if self._obs_emergency:
                emergency = True
                reasons.append(f'obstacle: {self._obs_behavior}')
        else:
            speed_caps.append(SAFE_SPEED_RATIO)
            reasons.append('obstacle: data timeout')

        # ── En kısıtlayıcı hız sınırını uygula ──
        effective_cap = min(speed_caps) if speed_caps else 1.0

        # ── Üstten gelen komut (otonom kontrol veya teleop) ──
        user_linear = self._raw_twist.linear.x
        user_angular = self._raw_twist.angular.z

        # Komut timeout → üst katman sustu: güvenli tarafta kal, dur
        cmd_stale = self._raw_cmd_time is None or (now - self._raw_cmd_time) > 2.0
        if cmd_stale:
            user_angular = 0.0
            user_linear = 0.0

        # ── Hedef hızı belirle ──
        # Üstten gelen hız TEMEL alınır (otonom kontrolün viraj yavaşlaması korunur);
        # bu node yalnızca güvenlik sınırını (effective_cap) uygular.
        if user_linear < -0.01:
            # Geri vites (manuel teleop veya park manevrası) — hız sınırı uygulanır
            target_linear = -min(abs(user_linear), REV_SPEED) * effective_cap
        else:
            # Üst katmanın istediği hız × güvenlik katsayısı (MAX_SPEED aşılmaz)
            target_linear = min(user_linear, MAX_SPEED) * effective_cap
            # Sıfıra çok yakınsa minimum seyir hızını koru (tam durma değilse).
            # İSTİSNA: engel kısıtı VEYA sensör/algı zaman aşımı aktifken taban uygulanmaz;
            # aksi halde SAFE_SPEED_RATIO güvenlik yavaşlatması MIN_SPEED ile ezilir.
            obs_constrains = obs_ok and (
                self._obs_behavior != 'clear' or self._obs_speed_cap < 1.0)
            any_sensor_timeout = not (light_ok and sign_ok and obs_ok)
            if (user_linear >= MIN_SPEED and 0.0 < target_linear < MIN_SPEED
                    and not emergency and not obs_constrains and not any_sensor_timeout):
                target_linear = MIN_SPEED

            # EĞRİLİK TAVANI EN SONDA: MIN_SPEED tabanını da EZER. Taban "düz yolda
            # sürünme" içindir; virajda araç yavaşlayabilmeli (bkz. _curvature_speed_cap).
            curv_cap = _curvature_speed_cap(user_linear, user_angular)
            if target_linear > curv_cap:
                target_linear = curv_cap

        # ── Çıkış komutu oluştur ──
        out = Twist()

        if emergency:
            # Acil durum: tam duruş, direksiyon sıfırla
            out.linear.x = 0.0
            out.angular.z = 0.0
        else:
            # Direksiyonu, hıza uygulanan oranla ÖLÇEKLE ki yörünge eğriliği
            # (omega/v) korunsun. Ackermann'da hız düşüp omega aynı kalırsa
            # direksiyon açısı keskinleşir ve araç viraj içinde yoldan çıkar.
            if abs(user_linear) > 1e-3:
                out.angular.z = user_angular * (target_linear / user_linear)
            else:
                out.angular.z = user_angular
            out.linear.x = target_linear

        self._pub_cmd.publish(out)

        # ── Debug durum mesajı (throttled) ──
        state_msg = String()
        state_msg.data = (
            f"emergency:{emergency}|"
            f"speed_cap:{effective_cap:.2f}|"
            f"target:{user_linear:.2f}|"
            f"cmd_linear:{out.linear.x:.2f}|"
            f"cmd_angular:{out.angular.z:.2f}|"
            f"user_steer:{user_angular:.2f}|"
            f"light_ok:{light_ok}|sign_ok:{sign_ok}|obs_ok:{obs_ok}|"
            f"behavior:{self._obs_behavior}|"
            f"reasons:{' '.join(reasons)}"
        )
        self._pub_state.publish(state_msg)

        # Log
        if emergency:
            status = "ACIL DURUS"
        elif out.linear.x < 0:
            status = f"GERI {abs(out.linear.x):.1f}m/s"
        else:
            status = f"seyir {out.linear.x:.1f}m/s"
        self.get_logger().info(
            f'{status} | cap={effective_cap:.0%} | '
            f'light={self._light_speed_cap:.0%} sign={self._sign_speed_cap:.0%} obs={self._obs_speed_cap:.0%} | '
            f'direksiyon={out.angular.z:.2f}',
            throttle_duration_sec=1.0)


def main(args=None):
    rclpy.init(args=args)
    node = SpeedControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        # Ctrl+C'de launch context'i zaten kapatmış olabilir — çifte shutdown hatası basma
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
