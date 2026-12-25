#!/usr/bin/env python3
"""
final_odom_node — dünya çerçeveli nihai odometri (SİM UYARLAMASI).

Kaynak: DEOS_MimariDev/perception/sensor_fusion/final_odom_node.py
Mimaride bu node bir SEÇİCİdir: taze ise LiDAR ICP odomu, değilse EKF odomu
50 Hz'de /deos/localization/odom/final'e aynen geçirir. Sim'de ICP/EKF yığını
yok; onların işlevini (driftsiz dünya-çerçeveli konumlama) şu füzyon üstlenir:

  - POZİSYON  ← /gps/fix   (NavSat; dünya SDF'indeki datumdan ENU'ya çevrilir)
  - YÖNELİM   ← /imu/data  (Gazebo IMU'su spawn yönüne göreli ve driftsizdir;
                            spawn_yaw ile bileşkelenince gerçek dünya yaw'ı verir.
                            Tekerlek odometrisinin yaw'ı DRİFT eder — kullanılmaz.)
  - HIZ (twist) ← /odom    (gövde çerçevesinde; dönüşüm gerekmez)

İlk GPS fix'i gelene kadar pozisyon, /odom'un spawn pozuyla dünyaya taşınmış
hali olarak yayınlanır (yedek yol; tekerlek odometrisi olduğu için driftlidir).

Çıkış: nav_msgs/Odometry, frame_id='world' (ENU: +X=Doğu, +Y=Kuzey), 50 Hz.

YÖN SÖZLEŞMESİ: orientation STANDART ENU yaw taşır (0=Doğu, saat yönü tersi).
mission_planning'in beklediği pusula yönü (0=Kuzey, saat yönü) TÜKETİCİDE
çevrilmelidir: compass_deg = (90 − enu_yaw_deg) % 360. (3. adım uyarlamasında
mission_planning_node'a sim parametresi olarak eklenecek.)

datum_lat/lon dünya SDF'indeki <spherical_coordinates> ile, spawn_* launch'taki
`create` argümanlarıyla AYNI kalmalıdır; gazebo.launch.py hepsini tek yerden besler.
"""

import math
import os
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix
from tf2_ros import TransformBroadcaster

from geo_utils import BASE_TO_CENTER_Y, wgs84_meters_per_deg

_POS_COV_GPS = [
    0.25, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.25, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.02, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.02, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.01,
]
_POS_COV_DR = [
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.5, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.05, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.05, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.05,
]
_TWIST_COV_DEFAULT = [
    0.05, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.05, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.1, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.05, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.05, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.02,
]


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Hamilton product for (w, x, y, z) quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_rotate_xy(q: tuple[float, float, float, float], x: float, y: float) -> tuple[float, float]:
    """Rotate 2D point by yaw component of (w, x, y, z) quaternion."""
    qw, qx, qy, qz = q
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


class FinalOdomNode(Node):
    def __init__(self):
        super().__init__("final_odom_node")

        # Launch'taki spawn pozuyla senkron tutulur (gazebo.launch.py SPAWN_* sabitleri)
        self.declare_parameter("spawn_x", 45.31)
        self.declare_parameter("spawn_y", 16.0)
        self.declare_parameter("spawn_z", 0.51)
        self.declare_parameter("spawn_yaw", 1.58)
        # Dünya SDF'indeki <spherical_coordinates> ile senkron tutulur
        self.declare_parameter("datum_lat", 40.7899)
        self.declare_parameter("datum_lon", 29.5089)
        self.declare_parameter("datum_alt", 30.0)
        # GPS anteninin base_link'e göre montaj ofseti (URDF gps_sensor joint origin'i).
        # NavSat pozisyonu anten konumudur; araç merkezine bu ofset geri çekilir.
        self.declare_parameter("gps_offset_x", -0.81835)
        self.declare_parameter("gps_offset_y", BASE_TO_CENTER_Y)
        self.declare_parameter("gps_offset_z", 0.0265)
        self.declare_parameter("gps_timeout_s", 2.5)
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("odom_frame_id", "odom")
        self.declare_parameter("child_frame_id", "base_link")
        self.declare_parameter("publish_tf", True)
        # Sim köprüsü topic'leri (mimaride deos_topic_layout'tan gelir)
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("gps_topic", "/gps/fix")
        self.declare_parameter("imu_topic", "/imu/data")
        self.declare_parameter("out_topic", "/localization/odom/final")

        self._sx = float(self.get_parameter("spawn_x").value)
        self._sy = float(self.get_parameter("spawn_y").value)
        self._sz = float(self.get_parameter("spawn_z").value)
        self._syaw = float(self.get_parameter("spawn_yaw").value)
        self._cos = math.cos(self._syaw)
        self._sin = math.sin(self._syaw)
        # Spawn yaw'ını saf-z quaternion olarak önden hazırla (q_world = q_spawn ⊗ q_imu)
        self._qs_z = math.sin(self._syaw / 2.0)
        self._qs_w = math.cos(self._syaw / 2.0)

        self._lat0_deg = float(self.get_parameter("datum_lat").value)
        self._lon0_deg = float(self.get_parameter("datum_lon").value)
        self._alt0 = float(self.get_parameter("datum_alt").value)
        self._m_per_deg_lat, self._m_per_deg_lon = wgs84_meters_per_deg(self._lat0_deg)

        self._gps_ox = float(self.get_parameter("gps_offset_x").value)
        self._gps_oy = float(self.get_parameter("gps_offset_y").value)
        self._gps_oz = float(self.get_parameter("gps_offset_z").value)
        self._gps_timeout_s = float(self.get_parameter("gps_timeout_s").value)
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._odom_frame_id = str(self.get_parameter("odom_frame_id").value)
        self._child_frame_id = str(self.get_parameter("child_frame_id").value)
        self._publish_tf = bool(self.get_parameter("publish_tf").value)

        self._odom: Odometry | None = None
        self._gps: NavSatFix | None = None
        self._gps_stamp: float = -float("inf")
        self._gps_anchor: tuple[float, float, float, float, float, float] | None = None
        self._imu: Imu | None = None

        self.create_subscription(
            Odometry, str(self.get_parameter("odom_topic").value), self._odom_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            NavSatFix, str(self.get_parameter("gps_topic").value), self._gps_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Imu, str(self.get_parameter("imu_topic").value), self._imu_cb, qos_profile_sensor_data
        )
        self._pub = self.create_publisher(Odometry, str(self.get_parameter("out_topic").value), 10)
        self._tf_broadcaster = TransformBroadcaster(self) if self._publish_tf else None

        self.create_timer(0.02, self._tick)  # 50 Hz — mimarideki kadans
        self.get_logger().info(
            f"final_odom_node ready — GPS+IMU+odom füzyonu, datum=({self._lat0_deg}, {self._lon0_deg}, alt={self._alt0}), "
            f"spawn=({self._sx:.2f}, {self._sy:.2f}, yaw={self._syaw:.2f}) "
            f"-> out={str(self.get_parameter('out_topic').value)}"
        )

    def _now_s(self) -> float:
        if getattr(self, "_clock", None) is not None:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _world_yaw(self) -> float:
        wyaw = self._syaw
        if self._imu is not None:
            q = self._imu.orientation
            wyaw += math.atan2(
                2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
        elif self._odom is not None:
            q = self._odom.pose.pose.orientation
            wyaw += math.atan2(
                2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
        return wyaw

    def _odom_cb(self, msg: Odometry) -> None:
        self._odom = msg

    def _gps_cb(self, msg: NavSatFix) -> None:
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)):
            return
        self._gps = msg
        self._gps_stamp = self._now_s()
        if self._odom is not None:
            gx = (float(msg.longitude) - self._lon0_deg) * self._m_per_deg_lon
            gy = (float(msg.latitude) - self._lat0_deg) * self._m_per_deg_lat
            wyaw = self._world_yaw()
            c, s = math.cos(wyaw), math.sin(wyaw)
            wx = gx - (c * self._gps_ox - s * self._gps_oy)
            wy = gy - (s * self._gps_ox + c * self._gps_oy)
            wz = (
                float(msg.altitude) - self._alt0 - self._gps_oz
                if math.isfinite(msg.altitude)
                else self._sz
            )
            op = self._odom.pose.pose.position
            self._gps_anchor = (wx, wy, wz, float(op.x), float(op.y), float(op.z))

    def _imu_cb(self, msg: Imu) -> None:
        self._imu = msg

    def _tick(self) -> None:
        if self._odom is None and self._gps is None:
            return

        now = self._now_s()
        gps_fresh = (
            self._gps is not None
            and math.isfinite(self._gps_stamp)
            and (now - self._gps_stamp) <= self._gps_timeout_s
        )
        if not gps_fresh and self._odom is None:
            return

        out = Odometry()
        out.header.frame_id = getattr(self, "_frame_id", "map")
        out.child_frame_id = getattr(self, "_child_frame_id", "base_link")
        if getattr(self, "_clock", None) is not None:
            out.header.stamp = self.get_clock().now().to_msg()
        elif gps_fresh and self._gps is not None:
            out.header.stamp = self._gps.header.stamp
        elif self._odom is not None:
            out.header.stamp = self._odom.header.stamp

        if gps_fresh and self._gps is not None:
            # Pozisyon: GPS -> datum civarı yerel ENU; anten ofseti araç merkezine geri çekilir
            gx = (float(self._gps.longitude) - self._lon0_deg) * self._m_per_deg_lon
            gy = (float(self._gps.latitude) - self._lat0_deg) * self._m_per_deg_lat
            wyaw = self._world_yaw()
            c, s = math.cos(wyaw), math.sin(wyaw)
            out.pose.pose.position.x = gx - (c * self._gps_ox - s * self._gps_oy)
            out.pose.pose.position.y = gy - (s * self._gps_ox + c * self._gps_oy)
            alt = float(self._gps.altitude)
            out.pose.pose.position.z = (
                alt - self._alt0 - self._gps_oz if math.isfinite(alt) else self._sz
            )
            cov = list(_POS_COV_GPS)
            gps_var = float(self._gps.position_covariance[0]) if len(self._gps.position_covariance) > 0 else 0.0
            if math.isfinite(gps_var) and gps_var > 0.0:
                cov[0] = max(0.01, gps_var)
                cov[7] = max(0.01, float(self._gps.position_covariance[4]) if len(self._gps.position_covariance) > 4 else gps_var)
            out.pose.covariance = cov
        else:
            # Yedek yol (ilk fix öncesi veya GPS kesintisi): son GPS çapası veya spawn + /odom
            op = self._odom.pose.pose.position
            anchor = getattr(self, "_gps_anchor", None)
            if anchor is not None:
                wx0, wy0, wz0, ox0, oy0, oz0 = anchor
                dx, dy, dz = float(op.x) - ox0, float(op.y) - oy0, float(op.z) - oz0
            else:
                wx0, wy0, wz0 = self._sx, self._sy, self._sz
                dx, dy, dz = float(op.x), float(op.y), float(op.z)
            out.pose.pose.position.x = wx0 + dx * self._cos - dy * self._sin
            out.pose.pose.position.y = wy0 + dx * self._sin + dy * self._cos
            out.pose.pose.position.z = wz0 + dz
            cov = list(_POS_COV_DR)
            if self._imu is None:
                cov[35] = 0.2
            out.pose.covariance = cov

        if self._imu is not None:
            # Yönelim: q_world = q_spawn(saf z) ⊗ q_imu  (IMU spawn'a göreli, driftsiz)
            q = self._imu.orientation
            qw, qx, qy, qz = _quat_mul(
                (self._qs_w, 0.0, 0.0, self._qs_z), (q.w, q.x, q.y, q.z)
            )
        elif self._odom is not None:
            # Yedek yol: tekerlek odomu yaw'ı (drift eder — sadece IMU yokken)
            q = self._odom.pose.pose.orientation
            qw, qx, qy, qz = _quat_mul(
                (self._qs_w, 0.0, 0.0, self._qs_z), (q.w, q.x, q.y, q.z)
            )
        else:
            qw, qx, qy, qz = self._qs_w, 0.0, 0.0, self._qs_z

        out.pose.pose.orientation.w = qw
        out.pose.pose.orientation.x = qx
        out.pose.pose.orientation.y = qy
        out.pose.pose.orientation.z = qz

        if self._odom is not None:
            out.twist = self._odom.twist  # gövde çerçevesi; dönüşüm gerekmez
            if not any(v > 0.0 for v in out.twist.covariance):
                out.twist.covariance = list(_TWIST_COV_DEFAULT)
        else:
            out.twist.covariance = list(_TWIST_COV_DEFAULT)

        self._pub.publish(out)

        tf_bcast = getattr(self, "_tf_broadcaster", None)
        if tf_bcast is not None:
            t = TransformStamped()
            t.header.stamp = out.header.stamp
            t.header.frame_id = out.header.frame_id
            t.child_frame_id = getattr(self, "_odom_frame_id", "odom")
            q_map_base = (qw, qx, qy, qz)
            if self._odom is not None:
                oq = self._odom.pose.pose.orientation
                q_odom_inv = (oq.w, -oq.x, -oq.y, -oq.z)
                q_mo = _quat_mul(q_map_base, q_odom_inv)
                op = self._odom.pose.pose.position
                rx, ry = _quat_rotate_xy(q_mo, float(op.x), float(op.y))
                tx = out.pose.pose.position.x - rx
                ty = out.pose.pose.position.y - ry
            else:
                q_mo = q_map_base
                tx = self._sx
                ty = self._sy
            t.transform.translation.x = tx
            t.transform.translation.y = ty
            t.transform.translation.z = 0.0
            t.transform.rotation.w = q_mo[0]
            t.transform.rotation.x = q_mo[1]
            t.transform.rotation.y = q_mo[2]
            t.transform.rotation.z = q_mo[3]
            tf_bcast.sendTransform(t)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FinalOdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
