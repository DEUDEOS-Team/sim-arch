#!/usr/bin/env python3
"""
camera_perception_node.py
--------------------------
ROS 2 wrapper: /camera/image → detection.onnx → /perception/detections + görselleştirme.

29 sınıf tespit yapar (trafik levhaları, ışıklar, koni, bariyer, yaya) ve
/perception/detections (Float32MultiArray) konusuna yayınlar.
Aynı zamanda OpenCV penceresinde canlı gösterim sunar.

Bu dosya SADECE altyapıdır — ONNX inference ve ROS iletişimi.
Algoritma mantığı algorithm modüllerindedir.
"""

import os
import sys
import time

# deos_algorithms import'ları için sys.path düzenlemesi
_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import cv2
import numpy as np
import onnxruntime as ort

from remote_onnx_client import RemoteOnnxClient, short_provider_tag

# ─── Algoritma modülleri (sadece veri dönüşümü için, mantık değiştirilmez) ───
from perception_fusion import PerceptionFrame, fuse
from sensors.types import StereoBbox

# ─── AYARLAR ─────────────────────────────────────────────────
IMG_SIZE        = 640
CONF_THRESH     = 0.40
IOU_THRESH      = 0.45
PROCESS_EVERY_N = 3       # her N kareden birini işle
SHOW_WINDOW     = False   # varsayılan headless güvenli
WINDOW_NAME     = "Kamera Algılama (detection.onnx)"

# 29 sınıf — Türkçe isimler (algoritma modülleriyle uyumlu)
CLASS_NAMES = {
    0:  'doner kavsak',            1:  'dur tabelası',
    2:  'durak',                   3:  'girilmez',
    4:  'iki yonlu yol',           5:  'ileri mecburi',
    6:  'ileri ve saga mecburi yon', 7:  'ileri ve sola mecburi yon',
    8:  'ileriden saga mecburi yon', 9:  'ileriden sola mecburi yon',
    10: 'isikli isaret cihazi',    11: 'kirmizi isik',
    12: 'park',                    13: 'park yapilmaz',
    14: 'sag seridin sonu',        15: 'saga donulmez',
    16: 'saga mecburi',            17: 'sağdan gidiniz',
    18: 'sari isik',               19: 'sol seridin sonu',
    20: 'sola donulmez',           21: 'sola mecburi',
    22: 'soldan gidin',            23: 'tunel',
    24: 'yaya gecidi',             25: 'yesil isik',
    26: 'trafik konisi',           27: 'bariyer',
    28: 'yaya',
}

# Hata ayıklama: her sınıfa sabit renk
np.random.seed(42)
COLORS = {i: tuple(int(c) for c in np.random.randint(80, 255, 3)) for i in CLASS_NAMES}


class CameraPerceptionNode(Node):
    """Kamera görüntüsünü ONNX modeliyle işleyen ROS 2 düğümü."""

    def __init__(self):
        super().__init__('camera_perception_node')

        # ── Parametreler ──
        self.declare_parameter('model_path', '')
        self.declare_parameter('conf_threshold', CONF_THRESH)
        self.declare_parameter('process_every_n', PROCESS_EVERY_N)
        self.declare_parameter('show_window', SHOW_WINDOW)
        self.declare_parameter('onnx_threads', 0)
        self.declare_parameter('min_infer_interval_s', 0.0)
        self.declare_parameter('remote_host', '')
        self.declare_parameter('remote_port', 5555)
        self.declare_parameter('remote_model', 'det')
        self.declare_parameter('remote_timeout_s', 2.0)
        self.declare_parameter('remote_fp16', False)

        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self._conf_thresh = float(self.get_parameter('conf_threshold').get_parameter_value().double_value)
        self._process_every_n = max(1, int(self.get_parameter('process_every_n').get_parameter_value().integer_value))
        self._show_window = self.get_parameter('show_window').get_parameter_value().bool_value
        self._onnx_threads = max(0, int(self.get_parameter('onnx_threads').get_parameter_value().integer_value))
        self._min_infer_interval_s = max(
            0.0, float(self.get_parameter('min_infer_interval_s').get_parameter_value().double_value)
        )
        self._remote_host = str(self.get_parameter('remote_host').value).strip()
        self._remote_port = int(self.get_parameter('remote_port').value)
        self._remote_model = str(self.get_parameter('remote_model').value).strip() or 'det'
        self._remote_timeout_s = float(self.get_parameter('remote_timeout_s').value)
        self._remote_fp16 = bool(self.get_parameter('remote_fp16').value)

        # ── ONNX oturumu (varsa uzak Host NPU/GPU, yoksa yerel CPU) ──
        self._model_path = model_path
        self._session = None
        self._input_name = None
        self._remote = None
        self._remote_active = False
        self._remote_tag = ''
        self._remote_retry_after = 0.0

        if self._remote_host:
            self._remote = RemoteOnnxClient(
                host=self._remote_host,
                port=self._remote_port,
                model=self._remote_model,
                timeout_s=self._remote_timeout_s,
                out_fp16=self._remote_fp16,
            )
            try:
                info = self._remote.ping()
                models_meta = info.get('models', {})
                if self._remote_model in models_meta:
                    prov = str(models_meta[self._remote_model].get('provider', ''))
                    self._remote_active = True
                    self._remote_tag = short_provider_tag(prov)
                    self.get_logger().info(
                        f'✅ Uzak NPU aktif: {self._remote_host}:{self._remote_port} '
                        f'model={self._remote_model} ({self._remote_tag})'
                    )
                else:
                    raise RuntimeError(
                        f"Sunucuda '{self._remote_model}' modeli yüklü değil (mevcut: {sorted(models_meta)})"
                    )
            except Exception as e:
                self._remote_active = False
                self._remote_retry_after = time.monotonic() + 5.0
                self.get_logger().warn(
                    f'Uzak NPU erişilemedi ({self._remote_host}:{self._remote_port}: {e}); '
                    f'yerel CPU oturumuna düşülüyor.'
                )
                self._ensure_local_session()
        else:
            self._ensure_local_session()

        # ── cv_bridge ──
        self._bridge = CvBridge()

        # ── Durum ──
        self._frame_count = 0
        self._last_dets: list[float] = []    # [x1,y1,x2,y2,score,cls_id]*N
        self._last_vis = None                 # son görselleştirme karesi
        self._last_infer_mono = -float('inf')

        # ── ROS iletişimi ──
        self._sub = self.create_subscription(
            Image, '/camera/image', self._image_callback, qos_profile_sensor_data)

        self._pub_dets = self.create_publisher(
            Float32MultiArray, '/perception/detections', 10)

        self._pub_vis = self.create_publisher(
            Image, '/perception/sign_image', 10)

        self.get_logger().info(
            f'CameraPerceptionNode başlatıldı. '
            f'Her {self._process_every_n} karede bir inference. '
            f'Pencere: {"açık" if self._show_window else "kapalı"}'
        )

    def _image_callback(self, msg: Image) -> None:
        self._frame_count += 1

        # Atlanan karelerde eski tespitleri yeniden basma (sayaçlar 3x şişmesin)
        every_n = max(1, int(getattr(self, '_process_every_n', PROCESS_EVERY_N)))
        if self._frame_count % every_n != 0:
            if getattr(self, '_show_window', False) and getattr(self, '_last_vis', None) is not None:
                cv2.waitKey(1)
            return

        min_interval = float(getattr(self, '_min_infer_interval_s', 0.0))
        if min_interval > 0.0:
            now_m = time.monotonic()
            if (now_m - getattr(self, '_last_infer_mono', -float('inf'))) < min_interval:
                return
            self._last_infer_mono = now_m

        # ── Görüntüyü çöz ──
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f'Görüntü çözme hatası: {e}')
            return

        if not self._run_inference(frame):
            return

        self._publish_detections()

        # ── Görselleştirme ──
        need_vis = bool(getattr(self, '_show_window', False)) or (
            hasattr(self._pub_vis, 'get_subscription_count')
            and self._pub_vis.get_subscription_count() > 0
        )
        if need_vis and self._last_vis is not None:
            try:
                vis_msg = self._bridge.cv2_to_imgmsg(self._last_vis, 'bgr8')
                vis_msg.header.stamp = msg.header.stamp
                self._pub_vis.publish(vis_msg)
            except Exception as e:
                self.get_logger().error(f'Görüntü yayınlama hatası: {e}')

        # ── Debug penceresi ──
        if self._show_window and self._last_vis is not None:
            cv2.imshow(WINDOW_NAME, self._last_vis)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                self.get_logger().info('ESC — pencere kapatılıyor')
                cv2.destroyWindow(WINDOW_NAME)
                self._show_window = False

    @staticmethod
    def _letterbox(
        frame: np.ndarray, target_size: int = IMG_SIZE
    ) -> tuple[np.ndarray, float, int, int]:
        """Görüntüyü en-boy oranını koruyarak target_size x target_size'a pad'le."""
        h, w = frame.shape[:2]
        scale = min(float(target_size) / max(w, 1), float(target_size) / max(h, 1))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        pad_left = (target_size - new_w) // 2
        pad_right = target_size - new_w - pad_left
        pad_top = (target_size - new_h) // 2
        pad_bottom = target_size - new_h - pad_top
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        return padded, scale, pad_left, pad_top

    def _run_inference(self, frame: np.ndarray) -> bool:
        """ONNX modeli ile bir kare işle."""
        h, w = frame.shape[:2]

        # Ön işleme: letterbox + BGR→RGB
        img, scale, pad_left, pad_top = self._letterbox(frame, IMG_SIZE)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Inference (varsa uzak Host NPU/GPU, yoksa yerel CPU)
        output = None
        now_m = time.monotonic()
        if self._remote is not None and (self._remote_active or now_m >= self._remote_retry_after):
            try:
                output, _srv_ms, prov = self._remote.infer_rgb_u8(img_rgb)
                if not self._remote_active:
                    self.get_logger().info(
                        f'✅ Uzak NPU bağlantısı kuruldu: {short_provider_tag(prov)}'
                    )
                self._remote_active = True
                self._remote_tag = short_provider_tag(prov)
            except Exception as e:
                self._remote_active = False
                self._remote_retry_after = now_m + 5.0
                self.get_logger().warn(
                    f'Uzak NPU inference hatası ({e}); yerel CPU oturumuna düşülüyor.',
                    throttle_duration_sec=5.0,
                )
                output = None

        if output is None:
            try:
                self._ensure_local_session()
                inp = np.expand_dims(np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1)), 0)
                output = self._session.run(None, {self._input_name: inp})
            except Exception as e:
                self.get_logger().error(f'Inference hatası: {e}')
                return False

        # Son işleme: (8400, 4+29) → bbox listesi (letterbox geri dönüşümlü + aktif conf_threshold)
        conf_thresh = float(getattr(self, '_conf_thresh', CONF_THRESH))
        bboxes, scores, class_ids = self._postprocess(
            output[0], w, h, conf_thresh=conf_thresh,
            scale=scale, pad_left=pad_left, pad_top=pad_top,
        )

        # ── Görselleştirme karesi oluştur (yalnız pencere veya abone varsa) ──
        need_vis = bool(getattr(self, '_show_window', False)) or (
            hasattr(self._pub_vis, 'get_subscription_count')
            and self._pub_vis.get_subscription_count() > 0
        )
        vis = frame.copy() if need_vis else None
        dets: list[float] = []

        for bbox, score, cls_id in zip(bboxes, scores, class_ids):
            x1, y1, x2, y2 = bbox
            cls_id_int = int(cls_id)
            if vis is not None:
                color = COLORS.get(cls_id_int, (0, 255, 0))

                # Bbox çiz
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

                # Etiket
                label = f"{CLASS_NAMES.get(cls_id_int, str(cls_id_int))} {score:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(vis, (int(x1), int(y1) - th - 6),
                              (int(x1) + tw + 4, int(y1)), color, -1)
                cv2.putText(vis, label, (int(x1) + 2, int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            # Tespit verisini topla
            dets.extend([float(x1), float(y1), float(x2), float(y2),
                         float(score), float(cls_id)])

        # FPS ve durum bilgisi
        if vis is not None:
            fps_text = f"Frame: {self._frame_count} | Tespit: {len(bboxes)}"
            cv2.putText(vis, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2, cv2.LINE_AA)

        self._last_dets = dets
        self._last_vis = vis

        # Log
        if len(bboxes) > 0:
            names = [CLASS_NAMES.get(int(c), str(int(c))) for c in class_ids[:5]]
            scores_subset = scores[:5] if hasattr(scores, '__len__') else [scores]
            self.get_logger().info(
                f'{len(bboxes)} tespit: {", ".join(f"{n}({s:.2f})" for n, s in zip(names, scores_subset))}',
                throttle_duration_sec=1.0)
        return True

    def _publish_detections(self) -> None:
        """Son bilinen tespit verisini /perception/detections'ta yayınla."""
        msg = Float32MultiArray()
        msg.data = self._last_dets if self._last_dets else []
        self._pub_dets.publish(msg)

    @staticmethod
    def _postprocess(
        output: np.ndarray,
        orig_w: int,
        orig_h: int,
        conf_thresh: float = CONF_THRESH,
        scale: float | None = None,
        pad_left: float = 0.0,
        pad_top: float = 0.0,
    ):
        """
        ONNX çıktısını (cx,cy,w,h + class scores) → bbox listesi olarak dönüştür.
        Altyapıdır — NMS ve letterbox ters koordinat dönüşümü.

        İki olası ONNX formatını destekler:
        - (1, 4+29, N): transp. gerekir → pred = output.squeeze(0).T  (N, 33)
        - (1, N, 4+29): transp. gerekmez → pred = output.squeeze(0)   (N, 33)
        """
        # Batch boyutunu kaldır
        if output.ndim == 3 and output.shape[0] == 1:
            output = output[0]  # (D0, D1) → şekline bağlı

        # Hangi eksenin 33 (4 bbox + 29 sınıf) olduğunu bul
        # Tipik YOLO: (8400, 33) → axis=1 = 33, ya da (33, 8400) → axis=0 = 33
        num_classes = 29
        if output.shape[-1] == 4 + num_classes:
            pred = output  # zaten (N, 33)
        elif output.shape[0] == 4 + num_classes:
            pred = output.T  # (33, N) → (N, 33)
        else:
            # Beklenmeyen format, en iyi tahmin
            pred = output.T if output.shape[0] < output.shape[1] else output

        boxes_cx = pred[:, :4]
        scores = np.max(pred[:, 4:], axis=1)
        class_ids = np.argmax(pred[:, 4:], axis=1)

        mask = scores > conf_thresh
        boxes_cx, scores, class_ids = boxes_cx[mask], scores[mask], class_ids[mask]
        if len(scores) == 0:
            return [], [], []

        if scale is None:
            sx, sy = orig_w / IMG_SIZE, orig_h / IMG_SIZE
            x1 = (boxes_cx[:, 0] - boxes_cx[:, 2] / 2) * sx
            y1 = (boxes_cx[:, 1] - boxes_cx[:, 3] / 2) * sy
            x2 = (boxes_cx[:, 0] + boxes_cx[:, 2] / 2) * sx
            y2 = (boxes_cx[:, 1] + boxes_cx[:, 3] / 2) * sy
        else:
            inv_s = 1.0 / max(float(scale), 1e-9)
            x1 = (boxes_cx[:, 0] - boxes_cx[:, 2] / 2 - pad_left) * inv_s
            y1 = (boxes_cx[:, 1] - boxes_cx[:, 3] / 2 - pad_top) * inv_s
            x2 = (boxes_cx[:, 0] + boxes_cx[:, 2] / 2 - pad_left) * inv_s
            y2 = (boxes_cx[:, 1] + boxes_cx[:, 3] / 2 - pad_top) * inv_s

        x1 = np.clip(x1, 0, orig_w).astype(int)
        y1 = np.clip(y1, 0, orig_h).astype(int)
        x2 = np.clip(x2, 0, orig_w).astype(int)
        y2 = np.clip(y2, 0, orig_h).astype(int)
        bboxes = np.stack([x1, y1, x2, y2], axis=1)

        # NMS
        idx = cv2.dnn.NMSBoxes(bboxes.tolist(), scores.tolist(), conf_thresh, IOU_THRESH)
        if len(idx) == 0:
            return [], [], []
        idx = idx.flatten()

        return bboxes[idx], scores[idx], class_ids[idx]

    def _ensure_local_session(self) -> None:
        """Yerel ONNX CPU oturumunu tembel şekilde yükler."""
        if self._session is not None:
            return
        providers = ['CPUExecutionProvider']
        sess_opts = ort.SessionOptions()
        if self._onnx_threads > 0:
            sess_opts.intra_op_num_threads = self._onnx_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            self._model_path, sess_options=sess_opts, providers=providers
        )
        self._input_name = self._session.get_inputs()[0].name
        self.get_logger().info(f'ONNX model yüklendi: {self._model_path}')
        self.get_logger().info(f'Kullanılan provider: {self._session.get_providers()[0]}')

    def close(self):
        if getattr(self, '_remote', None) is not None:
            try:
                self._remote.close()
            except Exception:
                pass
        if self._show_window:
            cv2.destroyAllWindows()

    def destroy_node(self):
        if getattr(self, '_remote', None) is not None:
            try:
                self._remote.close()
            except Exception:
                pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        pass
    finally:
        try:
            node.close()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass


if __name__ == '__main__':
    main()
