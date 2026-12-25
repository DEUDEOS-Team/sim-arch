#!/usr/bin/env python3
"""Standalone pure YUV420p (I420) + GPU (TensorRT/CUDA) / optional Mac NPU offload copy of camera_perception_node.py."""

import os
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

from yuv_npu_client import YuvNpuClient, _nms_xyxy, short_provider_tag
from gpu_session import GPU_PROVIDERS, create_session, short_label

IMG_SIZE = 640
CONF_THRESH = 0.40
IOU_THRESH = 0.45
PROCESS_EVERY_N = 3
SHOW_WINDOW = False
WINDOW_NAME = "Kamera Algılama (detection.onnx)"

CLASS_NAMES = {
    0: "doner kavsak",
    1: "dur tabelası",
    2: "durak",
    3: "girilmez",
    4: "iki yonlu yol",
    5: "ileri mecburi",
    6: "ileri ve saga mecburi yon",
    7: "ileri ve sola mecburi yon",
    8: "ileriden saga mecburi yon",
    9: "ileriden sola mecburi yon",
    10: "isikli isaret cihazi",
    11: "kirmizi isik",
    12: "park",
    13: "park yapilmaz",
    14: "sag seridin sonu",
    15: "saga donulmez",
    16: "saga mecburi",
    17: "sağdan gidiniz",
    18: "sari isik",
    19: "sol seridin sonu",
    20: "sola donulmez",
    21: "sola mecburi",
    22: "soldan gidin",
    23: "tunel",
    24: "yaya gecidi",
    25: "yesil isik",
    26: "trafik konisi",
    27: "bariyer",
    28: "yaya",
}

_color_rng = np.random.default_rng(42)
COLORS = {i: tuple(int(c) for c in _color_rng.integers(80, 255, 3)) for i in CLASS_NAMES}


def _decode_ros_image_fast(msg, bridge):
    """rgb8/bgr8 ROS Image mesajlarını sıfır-kopya np.frombuffer görünümüyle açar."""
    enc = getattr(msg, "encoding", "")
    if enc in ("rgb8", "bgr8"):
        h = int(msg.height)
        w = int(msg.width)
        step = int(getattr(msg, "step", 0) or (w * 3))
        if h > 0 and w > 0 and step >= w * 3:
            try:
                raw = np.frombuffer(msg.data, dtype=np.uint8)
            except TypeError:
                raw = None
            if raw is not None and raw.size >= h * step:
                if step == w * 3:
                    return raw[: h * step].reshape((h, w, 3)), enc
                rows = raw[: h * step].reshape((h, step))
                return np.ascontiguousarray(rows[:, : w * 3]).reshape((h, w, 3)), enc
    return bridge.imgmsg_to_cv2(msg, "bgr8"), "bgr8"


class CameraPerceptionYuvNode(Node):
    """Kamera görüntüsünü yerel GPU/CPU (TensorRT/CUDA) veya uzak YUV420p NPU ile işleyen ROS 2 düğümü."""

    def __init__(self):
        super().__init__("camera_perception_node")

        self.declare_parameter("model_path", "")
        self.declare_parameter("conf_threshold", CONF_THRESH)
        self.declare_parameter("process_every_n", PROCESS_EVERY_N)
        self.declare_parameter("show_window", SHOW_WINDOW)
        self.declare_parameter("onnx_threads", 0)
        self.declare_parameter("min_infer_interval_s", 0.0)
        self.declare_parameter("remote_host", "")
        self.declare_parameter("remote_port", 5555)
        self.declare_parameter("remote_model", "det")
        self.declare_parameter("remote_timeout_s", 2.0)
        self.declare_parameter("raw_out_fp16", True)
        self.declare_parameter("gpu_provider", "auto")
        self.declare_parameter("trt_fp16", True)

        model_path = self.get_parameter("model_path").get_parameter_value().string_value
        self._conf_thresh = float(self.get_parameter("conf_threshold").get_parameter_value().double_value)
        self._process_every_n = max(1, int(self.get_parameter("process_every_n").get_parameter_value().integer_value))
        self._show_window = self.get_parameter("show_window").get_parameter_value().bool_value
        self._onnx_threads = max(0, int(self.get_parameter("onnx_threads").get_parameter_value().integer_value))
        self._min_infer_interval_s = max(
            0.0, float(self.get_parameter("min_infer_interval_s").get_parameter_value().double_value)
        )
        self._remote_host = str(self.get_parameter("remote_host").value).strip()
        self._remote_port = int(self.get_parameter("remote_port").value)
        self._remote_model = str(self.get_parameter("remote_model").value).strip() or "det"
        self._remote_timeout_s = float(self.get_parameter("remote_timeout_s").value)
        self._raw_out_fp16 = bool(self.get_parameter("raw_out_fp16").value)
        self._gpu_provider = str(self.get_parameter("gpu_provider").value).strip() or "auto"
        self._trt_fp16 = bool(self.get_parameter("trt_fp16").value)

        self._model_path = model_path
        self._session = None
        self._input_name = None
        self._local_provider = "CPUExecutionProvider"
        self._on_gpu = False
        self._remote = None
        self._remote_active = False
        self._remote_tag = ""
        self._wire_prefix = "NPU-YUV"
        self._remote_retry_after = 0.0
        self._remote_closed = False

        if self._remote_host:
            self._remote = YuvNpuClient(
                host=self._remote_host,
                port=self._remote_port,
                timeout_s=self._remote_timeout_s,
                raw_out_fp16=self._raw_out_fp16,
            )
            try:
                info = self._remote.ping()
                models_meta = info.get("models", {})
                ops = set(info.get("ops", []))
                if not ({"infer_det_yuv", "infer_det_rgb", "infer_rgb_u8"} & ops):
                    raise RuntimeError(
                        "Sunucu 'infer_det_yuv', 'infer_det_rgb' veya 'infer_rgb_u8' desteklemiyor"
                    )
                if self._remote_model not in models_meta:
                    raise RuntimeError(
                        f"Sunucuda '{self._remote_model}' modeli yok (mevcut: {sorted(models_meta)})"
                    )
                prov = str(models_meta[self._remote_model].get("provider", ""))
                has_yuv = "infer_det_yuv" in ops
                self._wire_prefix = "NPU-YUV" if has_yuv else "NPU-YUV-FB"
                self._remote_active = True
                self._remote_tag = short_provider_tag(prov, self._wire_prefix)
                self.get_logger().info(
                    f"✅ Uzak YUV NPU aktif: {self._remote_host}:{self._remote_port} "
                    f"model={self._remote_model} ({self._remote_tag})"
                )
                if not has_yuv:
                    self._warn_missing_yuv(f"ops={sorted(ops)}")
            except Exception as e:
                self._remote_active = False
                self._remote_retry_after = time.monotonic() + 5.0
                self.get_logger().warn(
                    f"Uzak NPU erişilemedi ({self._remote_host}:{self._remote_port}: {e}); "
                    f"yerel GPU/CPU oturumuna düşülüyor."
                )
                self._ensure_local_session()
        else:
            self._ensure_local_session()

        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

        self._bridge = CvBridge()
        self._frame_count = 0
        self._last_dets: list[float] = []
        self._last_vis = None
        self._last_infer_mono = -float("inf")

        cam_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._sub = self.create_subscription(
            Image, "/camera/image", self._image_callback, cam_qos
        )
        self._pub_dets = self.create_publisher(Float32MultiArray, "/perception/detections", 10)
        self._pub_vis = self.create_publisher(Image, "/perception/sign_image", 10)

        self.get_logger().info(
            f"CameraPerceptionYuvNode başlatıldı. Her {self._process_every_n} karede bir inference. "
            f'Pencere: {"açık" if self._show_window else "kapalı"}'
        )

    def _warn_missing_yuv(self, detail: str) -> None:
        self.get_logger().warn(
            f"Mac NPU sunucusu YUV op (infer_det_yuv) desteklemiyor ({detail}); "
            f"yedek modda ({self._wire_prefix}) çalışılıyor. "
            f"Mac tarafında mac_npu_yuv_server.py başlatın.",
            throttle_duration_sec=10.0,
        )

    def _need_vis(self) -> bool:
        return bool(getattr(self, "_show_window", False)) or (
            hasattr(self._pub_vis, "get_subscription_count")
            and self._pub_vis.get_subscription_count() > 0
        )

    def _close_remote(self) -> None:
        if self._remote is not None and not getattr(self, "_remote_closed", False):
            self._remote_closed = True
            try:
                self._remote.close()
            except Exception:
                pass

    def _image_callback(self, msg: Image) -> None:
        self._frame_count += 1

        every_n = max(1, int(getattr(self, "_process_every_n", PROCESS_EVERY_N)))
        if self._frame_count % every_n != 0:
            if getattr(self, "_show_window", False) and getattr(self, "_last_vis", None) is not None:
                cv2.waitKey(1)
            return

        min_interval = float(getattr(self, "_min_infer_interval_s", 0.0))
        if min_interval > 0.0:
            now_m = time.monotonic()
            if (now_m - getattr(self, "_last_infer_mono", -float("inf"))) < min_interval:
                return
            self._last_infer_mono = now_m

        try:
            frame, frame_enc = _decode_ros_image_fast(msg, self._bridge)
        except Exception as e:
            self.get_logger().error(f"Görüntü çözme hatası: {e}")
            return

        if not self._run_inference(frame, frame_enc=frame_enc):
            return

        self._publish_detections()

        if self._need_vis() and self._last_vis is not None:
            try:
                vis_msg = self._bridge.cv2_to_imgmsg(self._last_vis, "bgr8")
                vis_msg.header.stamp = msg.header.stamp
                self._pub_vis.publish(vis_msg)
            except Exception as e:
                self.get_logger().error(f"Görüntü yayınlama hatası: {e}")

        if self._show_window and self._last_vis is not None:
            cv2.imshow(WINDOW_NAME, self._last_vis)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                self.get_logger().info("ESC — pencere kapatılıyor")
                cv2.destroyWindow(WINDOW_NAME)
                self._show_window = False

    @staticmethod
    def _letterbox(frame: np.ndarray, target_size: int = IMG_SIZE) -> tuple[np.ndarray, float, int, int]:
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
            resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return padded, scale, pad_left, pad_top

    def _run_inference(self, frame: np.ndarray, frame_enc: str = "bgr8") -> bool:
        h, w = frame.shape[:2]
        img, scale, pad_left, pad_top = self._letterbox(frame, IMG_SIZE)
        conf_thresh = float(getattr(self, "_conf_thresh", CONF_THRESH))

        used_remote = False
        now_m = time.monotonic()
        if self._remote is not None and (self._remote_active or now_m >= self._remote_retry_after):
            try:
                bboxes, scores, class_ids, meta = self._remote.infer_det_letterboxed(
                    img, w, h, scale, pad_left, pad_top, conf_thresh=conf_thresh, iou_thresh=IOU_THRESH, model=self._remote_model, input_encoding=frame_enc
                )
                mode = str(meta.get("mode", ""))
                prefix = "NPU-YUV" if mode == "yuv_compact" else "NPU-YUV-FB"
                tag = short_provider_tag(meta["provider"], prefix)
                if not self._remote_active:
                    self.get_logger().info(f"✅ Uzak YUV NPU bağlantısı kuruldu: {tag}")
                self._wire_prefix = prefix
                self._remote_active = True
                self._remote_tag = tag
                if mode != "yuv_compact":
                    self._warn_missing_yuv(f"mode={mode}")
                used_remote = True
            except Exception as e:
                self._remote_active = False
                self._remote_retry_after = time.monotonic() + 5.0
                self.get_logger().warn(
                    f"Uzak NPU inference hatası ({e}); yerel GPU/CPU oturumuna düşülüyor.",
                    throttle_duration_sec=5.0,
                )

        if not used_remote:
            try:
                self._ensure_local_session()
                img_rgb = (
                    img if frame_enc == "rgb8" else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ).astype(np.float32) * np.float32(1.0 / 255.0)
                inp = np.ascontiguousarray(
                    np.transpose(img_rgb, (2, 0, 1))[np.newaxis, ...], dtype=np.float32
                )
                output = self._session.run(None, {self._input_name: inp})
            except Exception as e:
                self.get_logger().error(f"Inference hatası: {e}")
                return False

            bboxes, scores, class_ids = self._postprocess(
                output[0], w, h, conf_thresh=conf_thresh, scale=scale, pad_left=pad_left, pad_top=pad_top
            )

        if self._need_vis():
            vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame_enc == "rgb8" else frame.copy()
        else:
            vis = None
        dets: list[float] = []

        for bbox, score, cls_id in zip(bboxes, scores, class_ids):
            x1, y1, x2, y2 = bbox
            cls_id_int = int(cls_id)
            if vis is not None:
                color = COLORS.get(cls_id_int, (0, 255, 0))
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"{CLASS_NAMES.get(cls_id_int, str(cls_id_int))} {score:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(vis, (int(x1), int(y1) - th - 6), (int(x1) + tw + 4, int(y1)), color, -1)
                cv2.putText(vis, label, (int(x1) + 2, int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            dets.extend([float(x1), float(y1), float(x2), float(y2), float(score), float(cls_id)])

        if vis is not None:
            backend = (
                self._remote_tag
                if used_remote
                else short_label(getattr(self, "_local_provider", "CPUExecutionProvider"))
            )
            cv2.putText(
                vis, f"[{backend}] Frame: {self._frame_count} | Tespit: {len(bboxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA
            )

        self._last_dets = dets
        self._last_vis = vis

        if len(bboxes) > 0:
            names = [CLASS_NAMES.get(int(c), str(int(c))) for c in class_ids[:5]]
            scores_subset = scores[:5] if hasattr(scores, "__len__") else [scores]
            self.get_logger().info(
                f'{len(bboxes)} tespit: {", ".join(f"{n}({s:.2f})" for n, s in zip(names, scores_subset))}',
                throttle_duration_sec=1.0,
            )
        return True

    def _publish_detections(self) -> None:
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
        if output.ndim == 3 and output.shape[0] == 1:
            output = output[0]
        num_classes = 29
        if output.shape[-1] == 4 + num_classes:
            pred = output
        elif output.shape[0] == 4 + num_classes:
            pred = output.T
        else:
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

        idx = _nms_xyxy(bboxes, scores, IOU_THRESH)
        if len(idx) == 0:
            return [], [], []
        return bboxes[idx], scores[idx], class_ids[idx]

    def _ensure_local_session(self) -> None:
        if self._session is not None:
            return
        self._session, self._local_provider = create_session(
            self._model_path,
            logger=self.get_logger(),
            mode=self._gpu_provider,
            fp16=self._trt_fp16,
            threads=self._onnx_threads,
        )
        self._input_name = self._session.get_inputs()[0].name
        self._on_gpu = self._local_provider in GPU_PROVIDERS
        self.get_logger().info(
            f"ONNX model yüklendi ({self._model_path}) aktif={self._local_provider} "
            f"({short_label(self._local_provider)})"
        )

    def close(self):
        self._close_remote()
        if self._show_window:
            cv2.destroyAllWindows()

    def destroy_node(self):
        self._close_remote()
        return super().destroy_node()


def main(args=None):
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    try:
        node = CameraPerceptionYuvNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            try:
                node.close()
            except Exception:
                pass
            try:
                node.destroy_node()
            except Exception:
                pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
