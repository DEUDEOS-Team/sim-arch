#!/usr/bin/env python3
"""Terminal (termios) tabanlı WASD klavye teleop düğümü — X11/pynput gerektirmez."""
import math
import select
import sys
import termios
import time
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

WHEEL_BASE = 1.675
MAX_SPEED = 5.56   # 20 km/h
REV_SPEED = 2.78   # 10 km/h
STEER_ANGLE = math.radians(30)
KEY_HOLD_S = 0.40  # terminal tekrar aralığında komutu koru, bırakınca dur

MSG = """
=== Araç Klavye Kontrolü (Terminal / termios) ===
  W        : İleri  (20 km/h)
  S        : Geri   (10 km/h)
  A        : Sol    (30°)
  D        : Sağ    (30°)
  W + A/D  : İleri + Direksiyon
  SPACE    : Fren + Düzelt
  Q / ESC  : Çıkış
=================================================
"""


class KeyboardTeleop(Node):
    def __init__(self):
        super().__init__('keyboard_teleop')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.timer = self.create_timer(0.05, self.publish_cmd)  # 20 Hz

        self._speed = 0.0
        self._speed_t = -float('inf')
        self._steer = 0.0
        self._steer_t = -float('inf')
        self._running = True
        self._tty_fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self._old_term = None

        if self._tty_fd is not None:
            self._old_term = termios.tcgetattr(self._tty_fd)
            tty.setcbreak(self._tty_fd)
            print(MSG, flush=True)
        else:
            self.get_logger().warn(
                'stdin bir TTY değil — keyboard_teleop etkileşimli terminalde çalıştırılmalı')

    def restore_terminal(self) -> None:
        if self._tty_fd is not None and self._old_term is not None:
            try:
                termios.tcsetattr(self._tty_fd, termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
            self._old_term = None

    def _poll_keys(self, now: float) -> None:
        if self._tty_fd is None:
            return
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = sys.stdin.read(1)
            if not ch:
                break
            c = ch.lower()
            if c == 'w':
                self._speed = MAX_SPEED
                self._speed_t = now
            elif c == 's':
                self._speed = -REV_SPEED
                self._speed_t = now
            elif c == 'a':
                self._steer = STEER_ANGLE
                self._steer_t = now
            elif c == 'd':
                self._steer = -STEER_ANGLE
                self._steer_t = now
            elif c == ' ':
                self._speed = 0.0
                self._steer = 0.0
                self._speed_t = now
                self._steer_t = now
            elif c in ('q', '\x1b', '\x03'):
                self._speed = 0.0
                self._steer = 0.0
                self._send(0.0, 0.0)
                self._running = False
                rclpy.shutdown()
                return

    def publish_cmd(self):
        if not self._running:
            return
        now = time.monotonic()
        self._poll_keys(now)
        if not self._running:
            return

        speed = self._speed if (now - self._speed_t) <= KEY_HOLD_S else 0.0
        steer = self._steer if (now - self._steer_t) <= KEY_HOLD_S else 0.0
        self._send(speed, steer)

    def _send(self, speed: float, steer: float) -> None:
        msg = Twist()
        msg.linear.x = float(speed)
        ref = speed if abs(speed) > 0.1 else 0.5
        msg.angular.z = float(ref * math.tan(steer) / WHEEL_BASE)
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = KeyboardTeleop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.restore_terminal()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
