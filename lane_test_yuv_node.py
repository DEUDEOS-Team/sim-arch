#!/usr/bin/env python3
"""
Şerit takip DENEME node'u (lane_test_node — Desktop V2-2 + YUV420p Mac NPU).

Görüntü işleme mantığı (preprocess / postprocess / curve fitting / çizim) Desktop V2-2
lane_test_node.py ile birebir aynıdır; uzak Host NPU/GPU desteği için
yuv_npu_client üzerinden ham 640x640 YUV420p (I420) kare taşır (~600 KB, ham RGB'nin
yarısı, sıfır JPEG/PNG DCT artefaktı) ve Mac bağlantısı düşerse otomatik yerel
ONNX GPU/CPU oturumuna geçer.
"""

import os
import sys
import threading
import time
import warnings

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from yuv_npu_client import (
    YuvNpuClient,
    _nms_xyxy,
    _prepare_yuv_i420_640,
    resize_proto_mask_band,
    short_provider_tag,
)
from gpu_session import GPU_PROVIDERS, create_session, short_label

# ─── AYARLAR ───────────────────────────────────────────
IMG_W, IMG_H = 640, 640
CONF_THRESH  = 0.40

# İstersen ROI'yi ekranın tam altına dayamak için ROI_BOT = 1.0 yapabilirsin
ROI_TOP   = 0.6
ROI_BOT   = 0.88
ROI_TOP_L = 0.05
ROI_TOP_R = 0.95
ROI_BOT_L = 0.05
ROI_BOT_R = 0.95

USE_NCHW = True

# ─── CURVE FITTING VE GÜVENLİK AYARLARI ────────────────
MIN_POINTS_FIT = 5

# ─── HAT STABİLİTESİ ───────────────────────────────────
# Kareler arası zamansal yumuşatma (EMA): cx = α·yeni + (1-α)·önceki (aynı y satırı için).
# Küçük α = daha stabil/yavaş tepki, büyük α = daha çevik/titrek. (0..1)
SMOOTH_ALPHA = 0.35

# Uzak blob filtresi: maskenin en alt bu oranlık bandı "araç altı" sayılır; o banttaki
# bileşene bağlı olmayan uzaktaki kopuk parçalar atılır.
BOTTOM_BAND_RATIO = 0.15

# ─── RENK PALETİ ───────────────────────────────────────
CLASS_COLORS = [
    (0, 255, 0),    # Class 0: Yeşil
    (255, 0, 0),    # Class 1: Mavi
    (0, 0, 255),    # Class 2: Kırmızı
    (0, 255, 255),  # Class 3: Sarı
]

_KERNEL7 = np.ones((7, 7), np.uint8)
_ROI_CACHE = {}

# ─── GÖRÜNTÜ İŞLEME FONKSİYONLARI ──────────────────────

def preprocess(frame, input_encoding='bgr8'):
    img = cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    if input_encoding != 'rgb8':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) * np.float32(1.0 / 255.0)
    if USE_NCHW:
        img = np.ascontiguousarray(
            np.transpose(img, (2, 0, 1))[np.newaxis, ...], dtype=np.float32
        )
    else:
        img = np.ascontiguousarray(img[np.newaxis, ...], dtype=np.float32)
    return img

def _per_class_nms_xyxy(bboxes, scores, masks, class_ids, iou_thresh=0.45):
    """Per-class xyxy NMS so cls:1 (adjacent lane) never suppresses cls:0 (ego lane)."""
    if len(bboxes) == 0:
        return [], [], [], []
    b = np.asarray(bboxes, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    c = np.asarray(class_ids, dtype=int)
    keep_all = []
    for cls_id in np.unique(c):
        c_idx = np.flatnonzero(c == cls_id)
        kept_local = _nms_xyxy(b[c_idx], s[c_idx], float(iou_thresh))
        keep_all.extend(c_idx[kept_local].tolist())
    if not keep_all:
        return [], [], [], []
    keep_all.sort(key=lambda i: float(s[i]), reverse=True)
    return (
        b[keep_all].astype(int),
        s[keep_all],
        [masks[i] for i in keep_all],
        c[keep_all],
    )


def _detect_orange_cones_band(frame, r0, r1, frame_enc='bgr8'):
    """Detect bright orange traffic cones in [0.45*h : r1] and return (cone_band, orange_px)."""
    h, w = frame.shape[:2]
    area_scale = (w * h) / (1280.0 * 720.0)
    min_orange = max(30, int(round(150 * area_scale)))
    min_comp_area = max(5, int(round(20 * area_scale)))
    y_top = max(0, min(r0, int(h * 0.45)))
    sub = frame[y_top:r1, :]
    hsv_code = cv2.COLOR_RGB2HSV if frame_enc == 'rgb8' else cv2.COLOR_BGR2HSV
    # Fast 2x-strided pre-check skips full-res HSV on non-cone dropout frames (~4x faster)
    hsv_ds = cv2.cvtColor(sub[::2, ::2], hsv_code)
    orange_ds = cv2.inRange(hsv_ds, (0, 120, 100), (22, 255, 255))
    if int(cv2.countNonZero(orange_ds)) < max(3, min_orange // 8):
        return np.zeros((r1 - r0, w), dtype=np.uint8), 0
    hsv = cv2.cvtColor(sub, hsv_code)
    orange = cv2.inRange(hsv, (0, 120, 100), (22, 255, 255))
    orange_px = int(cv2.countNonZero(orange))
    if orange_px < min_orange:
        return np.zeros((r1 - r0, w), dtype=np.uint8), orange_px

    num, _, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    cone_full = np.zeros((r1 - y_top, w), dtype=np.uint8)
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_comp_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        pad_x = max(4, int(bw * 0.25))
        pad_top = max(6, int(bh * 1.2))
        pad_bot = max(12, int(bh * 2.2))
        cone_full[
            max(0, y - pad_top) : min(r1 - y_top, y + bh + pad_bot),
            max(0, x - pad_x) : min(w, x + bw + pad_x),
        ] = 255
    return cone_full[r0 - y_top : r1 - y_top, :], orange_px


def fallback_lane_mask_from_markings(frame, frame_enc='bgr8'):
    """Cone-gated classical white-marking ego-lane recovery used ONLY when YOLO cls:0 drops out."""
    h, w = frame.shape[:2]
    _, _, roi_band, r0, r1 = _get_roi_cache(h, w)
    if r1 <= r0:
        return None, None

    sx = w / 1280.0
    sy = h / 720.0
    area_scale = sx * sy
    min_orange = max(30, int(round(150 * area_scale)))

    cone_band, orange_px = _detect_orange_cones_band(frame, r0, r1, frame_enc=frame_enc)
    if orange_px < min_orange:
        return None, None

    y_vp = 0.525 * h
    lane_w_slope = 2.98 * sx / max(sy, 1e-6)
    row_step = max(2, int(round(6 * sy)))
    run_gap = max(2, int(round(4 * sx)))
    min_run = max(2, int(round(4 * sx)))
    win_r = max(12, int(round(55 * sx)))
    win_l = max(10, int(round(45 * sx)))
    win_pad = max(2, int(round(4 * sx)))
    min_win = max(4, int(round(8 * sx)))
    min_sep = max(20, int(round(60 * sx)))

    y_top_roi = int(h * ROI_TOP)
    y_bot_roi = int(h * ROI_BOT)
    sample_y_full = [
        y_full
        for y_full in range(y_top_roi + row_step, y_bot_roi - 2, row_step)
        if 0 <= (y_full - r0) < (r1 - r0)
    ]
    if not sample_y_full:
        return None, None
    ys_local = np.asarray([y_full - r0 for y_full in sample_y_full], dtype=np.intp)

    band_s = frame[r0:r1, :][ys_local]
    roi_s = roi_band[ys_local] > 0
    cone_s = cone_band[ys_local] == 0
    c0, c1, c2 = band_s[:, :, 0], band_s[:, :, 1], band_s[:, :, 2]
    mx = np.maximum(np.maximum(c0, c1), c2)
    mn = np.minimum(np.minimum(c0, c1), c2)
    chroma = mx - mn

    white = ((mn >= 150) & (chroma <= 45) & roi_s & cone_s).astype(np.uint8)
    dark_shoulder = ((mx <= 30) & roi_s).astype(np.uint8)
    asphalt = ((mn >= 35) & (mx <= 125) & (chroma <= 30) & roi_s).astype(np.uint8)

    right_pts = []
    left_pts = []
    for row_idx, y_full in enumerate(sample_y_full):
        xs = np.flatnonzero(white[row_idx])
        if len(xs) == 0:
            continue
        splits = np.where(np.diff(xs) > run_gap)[0] + 1
        runs = [
            (int(r[0]), int(r[-1]), 0.5 * (int(r[0]) + int(r[-1])))
            for r in np.split(xs, splits)
            if len(r) >= min_run
        ]
        if not runs:
            continue

        row_right = None
        for x0, x1, xc in reversed(runs):
            if xc < w * 0.45:
                continue
            r_win = dark_shoulder[row_idx, min(w, x1 + win_pad) : min(w, x1 + win_r)]
            l_win = asphalt[row_idx, max(0, x0 - win_l) : max(0, x0 - max(1, win_pad - 1))]
            if len(r_win) >= min_win and r_win.mean() > 0.5 and len(l_win) >= min_win and l_win.mean() > 0.4:
                row_right = (x0, y_full)
                break
        if row_right is not None:
            right_pts.append(row_right)

        r_bound = row_right[0] if row_right is not None else w
        w_exp = max(100.0 * sx, lane_w_slope * max(25.0 * sy, y_full - y_vp))
        best_left = None
        best_err = 1e9
        for x0, x1, xc in runs:
            if x1 >= r_bound - min_sep:
                continue
            l_win = asphalt[row_idx, max(0, x0 - win_l) : max(0, x0 - win_pad)]
            r_win = asphalt[row_idx, min(w, x1 + win_pad) : min(w, x1 + win_l)]
            if len(l_win) >= min_win and l_win.mean() > 0.5 and len(r_win) >= min_win and r_win.mean() > 0.5:
                if row_right is not None:
                    err = abs((row_right[0] - x1) - w_exp)
                    if err < 0.50 * w_exp and err < best_err:
                        best_err = err
                        best_left = (x1, y_full)
                elif w * 0.10 <= xc <= w * 0.75:
                    err = abs(xc - w * 0.42)
                    if err < best_err:
                        best_err = err
                        best_left = (x1, y_full)
        if best_left is not None:
            left_pts.append(best_left)

    min_span_y = 25.0 * sy
    inlier_floor = 18.0 * sx

    def _fit_line(pts):
        if len(pts) < 4:
            return None
        ys = np.array([p[1] for p in pts], dtype=np.float32)
        xs = np.array([p[0] for p in pts], dtype=np.float32)
        if float(ys.max() - ys.min()) < min_span_y:
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                a, b = np.polyfit(ys, xs, 1)
                resid = np.abs(xs - (a * ys + b))
                inliers = resid <= max(inlier_floor, float(np.median(resid)) * 2.5)
                if int(inliers.sum()) < 4:
                    return None
                ys_i, xs_i = ys[inliers], xs[inliers]
                if float(ys_i.max() - ys_i.min()) < min_span_y:
                    return None
                a, b = np.polyfit(ys_i, xs_i, 1)
        except Exception:
            return None
        return float(a), float(b), int(inliers.sum())

    fit_r = _fit_line(right_pts)
    fit_l = _fit_line(left_pts)
    slope_scale = sx / max(sy, 1e-6)
    if fit_r is not None and not (0.2 * slope_scale < fit_r[0] < 4.5 * slope_scale):
        fit_r = None
    if fit_l is not None and not (-4.5 * slope_scale < fit_l[0] < 0.5 * slope_scale):
        fit_l = None
    if fit_r is None and fit_l is None:
        return None, None

    lane_band = np.zeros((r1 - r0, w), dtype=np.uint8)
    valid_rows = 0
    min_row_w = max(8, int(round(20 * sx)))
    for y_full in range(y_top_roi, y_bot_roi + 1):
        yl = y_full - r0
        if yl < 0 or yl >= (r1 - r0):
            continue
        w_exp = max(80.0 * sx, lane_w_slope * max(20.0 * sy, y_full - y_vp))
        if fit_l is not None and fit_r is not None:
            xl = fit_l[0] * y_full + fit_l[1]
            xr = fit_r[0] * y_full + fit_r[1]
            if not (0.50 * w_exp <= (xr - xl) <= 1.55 * w_exp):
                if fit_r[2] >= fit_l[2]:
                    xl = xr - w_exp
                else:
                    xr = xl + w_exp
        elif fit_r is not None:
            xr = fit_r[0] * y_full + fit_r[1]
            xl = xr - w_exp
        else:
            xl = fit_l[0] * y_full + fit_l[1]
            xr = xl + w_exp

        x0 = max(0, int(round(xl)))
        x1 = min(w - 1, int(round(xr)))
        if x1 > x0 + min_row_w:
            lane_band[yl, x0 : x1 + 1] = 1
            valid_rows += 1

    lane_band = cv2.bitwise_and(lane_band, roi_band)
    min_valid_rows = max(10, int(round(30 * sy)))
    min_lane_area = max(1000, int(round(5000 * area_scale)))
    if valid_rows < min_valid_rows or cv2.countNonZero(lane_band) < min_lane_area:
        return None, None

    nz_y, nz_x = np.nonzero(lane_band)
    bbox = [int(nz_x.min()), r0 + int(nz_y.min()), int(nz_x.max()), r0 + int(nz_y.max())]
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[r0:r1, :] = (lane_band > 0).astype(np.uint8)
    return full_mask, bbox


def postprocess(outputs, orig_w, orig_h):
    pred   = outputs[0][0].T
    protos = outputs[1][0]

    num_masks        = protos.shape[0]
    proto_h, proto_w = protos.shape[1], protos.shape[2]
    num_classes      = pred.shape[1] - 4 - num_masks

    boxes       = pred[:, :4]
    class_probs = pred[:, 4:4 + num_classes]
    mask_coeffs = pred[:, -num_masks:]

    scores    = np.max(class_probs, axis=1)
    class_ids = np.argmax(class_probs, axis=1)
    valid     = scores > CONF_THRESH

    boxes, scores, class_ids, mask_coeffs = (
        boxes[valid], scores[valid], class_ids[valid], mask_coeffs[valid]
    )
    if len(boxes) == 0:
        return [], [], [], []

    x1 = (boxes[:, 0] - boxes[:, 2] / 2) * orig_w / IMG_W
    y1 = (boxes[:, 1] - boxes[:, 3] / 2) * orig_h / IMG_H
    x2 = (boxes[:, 0] + boxes[:, 2] / 2) * orig_w / IMG_W
    y2 = (boxes[:, 1] + boxes[:, 3] / 2) * orig_h / IMG_H
    bboxes = np.stack([x1, y1, x2, y2], axis=1).astype(int)

    keep_all = []
    for cls_id in np.unique(class_ids):
        c_idx = np.flatnonzero(class_ids == cls_id)
        kept_local = _nms_xyxy(bboxes[c_idx], scores[c_idx], 0.45)
        keep_all.extend(c_idx[kept_local].tolist())
    if not keep_all:
        return [], [], [], []
    keep_all.sort(key=lambda i: float(scores[i]), reverse=True)
    idx = np.asarray(keep_all, dtype=np.int64)
    bboxes, scores, mask_coeffs, class_ids = (
        bboxes[idx], scores[idx], mask_coeffs[idx], class_ids[idx]
    )

    proto_flat = protos.reshape(num_masks, -1)
    masks = []
    for coeff in mask_coeffs:
        m = (coeff @ proto_flat).reshape(proto_h, proto_w)
        m = 1.0 / (1.0 + np.exp(-np.clip(m, -88.0, 88.0)))
        m = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        masks.append(m > 0.5)

    return bboxes, scores, masks, class_ids

def get_manual_roi_pts(h, w):
    return np.array([[(int(w * ROI_BOT_L), int(h * ROI_BOT)),
                      (int(w * ROI_BOT_R), int(h * ROI_BOT)),
                      (int(w * ROI_TOP_R), int(h * ROI_TOP)),
                      (int(w * ROI_TOP_L), int(h * ROI_TOP))]], dtype=np.int32)

def _get_roi_cache(h, w):
    key = (h, w, ROI_TOP, ROI_BOT, ROI_TOP_L, ROI_TOP_R, ROI_BOT_L, ROI_BOT_R)
    cached = _ROI_CACHE.get(key)
    if cached is not None:
        return cached
    roi_pts = get_manual_roi_pts(h, w)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, roi_pts, 255)
    nz_rows = np.flatnonzero(roi_mask.any(axis=1))
    if len(nz_rows) > 0:
        y_min = int(nz_rows[0])
        y_max = int(nz_rows[-1])
        r0 = max(0, y_min - 13)
        r1 = min(h, y_max + 14)
        roi_band = np.ascontiguousarray(roi_mask[r0:r1, :])
    else:
        r0, r1 = 0, 0
        roi_band = roi_mask[0:0, :]
    cached = (roi_pts, roi_mask, roi_band, r0, r1)
    _ROI_CACHE[key] = cached
    return cached

def _extract_mask_band(mask, h, w, r0, r1, is_proto_u8=False):
    if is_proto_u8:
        return resize_proto_mask_band(mask, w, h, r0, r1)
    if mask.shape[0] == h and mask.shape[1] == w:
        return np.ascontiguousarray(mask[r0:r1, :], dtype=np.uint8)
    return cv2.resize(
        mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )[r0:r1, :]

def keep_bottom_component(m, band_ratio=BOTTOM_BAND_RATIO, y_off=0, h_total=None):
    """Maskede aracın üzerinde olduğu (en alttaki) bölgeye bağlı bileşeni tutar;
    ona bağlı OLMAYAN uzaktaki kopuk blob'ları atar. Erozyon yok → ince yolu kırpmaz."""
    ys = np.flatnonzero(m.any(axis=1))
    if len(ys) == 0:
        return m
    num, labels = cv2.connectedComponents(m, connectivity=8)
    if num <= 2:
        return m  # tek bileşen var, ayıracak kopuk parça yok

    h_ref = m.shape[0] if h_total is None else int(h_total)
    y_bottom_local = int(ys[-1])
    y_bottom_full = y_off + y_bottom_local
    band_top_full = max(0, int(y_bottom_full - h_ref * band_ratio))
    band_top_local = max(0, band_top_full - y_off)
    band_labels = labels[band_top_local:y_bottom_local + 1, :]
    counts = np.bincount(band_labels.ravel(), minlength=num)
    counts[0] = 0
    if int(counts.max()) == 0:
        return m
    keep = int(counts.argmax())  # alt bantta en baskın bileşen = aracın yolu
    return (labels == keep).view(np.uint8)

def extract_center_points(frame, masks, class_ids, prev_state=None, masks_are_proto_u8=False):
    """Webots 'düz mod' mantığı + 3 stabilite eklentisi:
      (3) Birden çok cls-0 maske varsa ROI içinde EN BÜYÜK alanlı olanı seç (sıçramayı keser).
      (2) Her satırda x'lerin MEDIAN'ı (mean değil; aykırı piksellerden etkilenmez).
      (1) Kareler arası EMA: aynı y için cx = α·yeni + (1-α)·önceki (SMOOTH_ALPHA).
    Fit / MAX_JUMP / kayan-pencere YOK. İkinci dönüş, bir sonraki kareye taşınan
    {y: cx} yumuşatma durumudur."""
    h, w = frame.shape[:2]
    _, _, roi_band, r0, r1 = _get_roi_cache(h, w)

    prev_cx = prev_state if isinstance(prev_state, dict) else {}

    # (3) cls-0 maskeler içinden ROI'de en büyük alanlıyı seç (yalnızca ROI bandı [r0:r1])
    best_band, best_area = None, 0
    if r1 > r0:
        for mask, cls_id in zip(masks, class_ids):
            if cls_id != 0:
                continue
            m = _extract_mask_band(mask, h, w, r0, r1, is_proto_u8=masks_are_proto_u8)
            if cv2.countNonZero(m) == 0:
                continue
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _KERNEL7)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  _KERNEL7)
            cv2.bitwise_and(m, roi_band, dst=m)
            area = cv2.countNonZero(m)
            if area > best_area:
                best_area, best_band = area, m

    new_cx = {}
    pts = []
    best_m = None
    if best_band is not None:
        best_band = keep_bottom_component(best_band, y_off=r0, h_total=h)  # uzaktaki kopuk blob'ları at
        for y in range(h - 1, int(h * ROI_TOP), -15):
            if y < r0 or y >= r1:
                continue
            xs = np.flatnonzero(best_band[y - r0])
            n = len(xs)
            if n == 0:
                continue
            cx = 0.5 * (int(xs[(n - 1) >> 1]) + int(xs[n >> 1]))  # (2) exact median
            if y in prev_cx:                                      # (1) zamansal EMA
                cx = SMOOTH_ALPHA * cx + (1.0 - SMOOTH_ALPHA) * prev_cx[y]
            new_cx[y] = cx
            pts.append((int(round(cx)), y))
        best_m = np.zeros((h, w), dtype=np.uint8)
        best_m[r0:r1, :] = best_band

    all_pts = [pts] if len(pts) > 0 else []
    # best_m: seçilmiş ego-şerit maskesi (uint8 0/1, tam kare boyutunda) — engel
    # yol-içi doğrulaması için /perception/lane_mask olarak yayınlanır
    return all_pts, new_cx, best_m

def _blend_outside_texts(image, result, items, y_clip0, y_clip1):
    """ROI bandı dışındaki etiketleri yalnızca kendi küçük kutularında 0.55/0.45 harmanlar."""
    if not items or y_clip1 <= y_clip0:
        return
    w = image.shape[1]
    groups = []  # [x0, y0, x1, y1, [entries]]
    for entry in items:
        _, _, _, _, _, tx0, tx1, ty0, ty1 = entry
        py0 = max(y_clip0, ty0)
        py1 = min(y_clip1, ty1)
        px0 = max(0, tx0)
        px1 = min(w, tx1)
        if py1 <= py0 or px1 <= px0:
            continue
        merged = [px0, py0, px1, py1, [entry]]
        next_groups = []
        for g in groups:
            if not (g[2] <= merged[0] or merged[2] <= g[0] or g[3] <= merged[1] or merged[3] <= g[1]):
                merged[0] = min(merged[0], g[0])
                merged[1] = min(merged[1], g[1])
                merged[2] = max(merged[2], g[2])
                merged[3] = max(merged[3], g[3])
                merged[4].extend(g[4])
            else:
                next_groups.append(g)
        next_groups.append(merged)
        groups = next_groups

    for px0, py0, px1, py1, entries in groups:
        entries.sort(key=lambda e: e[0])
        src_patch = image[py0:py1, px0:px1]
        ov_patch = src_patch.copy()
        for _, text, x1, ty, color, _, _, _, _ in entries:
            cv2.putText(
                ov_patch, text, (x1 - px0, ty - py0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )
        cv2.addWeighted(src_patch, 0.55, ov_patch, 0.45, 0, dst=result[py0:py1, px0:px1])

def draw_results(
    image, bboxes, scores, masks, class_ids, all_smooth_pts,
    precomputed_cls0=None, masks_are_proto_u8=False,
):
    h, w = image.shape[:2]
    result = image.copy()

    roi_pts, _, roi_band, r0, r1 = _get_roi_cache(h, w)
    n_det = min(len(masks), len(class_ids), len(bboxes), len(scores))

    if n_det > 0:
        band_h = r1 - r0
        reusable_cls0 = None
        if precomputed_cls0 is not None and band_h > 0:
            cls0_count = sum(1 for i in range(n_det) if class_ids[i] == 0)
            if cls0_count == 1:
                pc_shape = precomputed_cls0.shape[:2]
                if pc_shape == (h, w):
                    reusable_cls0 = np.ascontiguousarray(precomputed_cls0[r0:r1, :], dtype=np.uint8)
                elif pc_shape == (band_h, w):
                    reusable_cls0 = np.ascontiguousarray(precomputed_cls0, dtype=np.uint8)

        band_src = image[r0:r1] if band_h > 0 else None
        overlay_band = band_src.copy() if band_h > 0 else None
        tmp_band = None
        band_modified = False
        above_texts = []
        below_texts = []

        for det_idx, (mask, cls_id, bbox, score) in enumerate(zip(masks, class_ids, bboxes, scores)):
            color = CLASS_COLORS[cls_id] if 0 <= cls_id < len(CLASS_COLORS) else (255, 255, 255)

            if band_h > 0:
                if cls_id == 0 and reusable_cls0 is not None:
                    m = reusable_cls0
                else:
                    # Webots ile aynı: CLOSE+OPEN morfoloji + ROI (gösterilen maske = kullanılan maske)
                    m = _extract_mask_band(mask, h, w, r0, r1, is_proto_u8=masks_are_proto_u8)
                    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _KERNEL7)
                    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  _KERNEL7)
                    m = cv2.bitwise_and(m, roi_band)
                    if cls_id == 0:
                        m = keep_bottom_component(m, y_off=r0, h_total=h)

                bx, by, bw, bh = cv2.boundingRect(m)
                if bw > 0 and bh > 0:
                    if tmp_band is None:
                        tmp_band = np.empty_like(overlay_band)
                    sub_ov = overlay_band[by:by + bh, bx:bx + bw]
                    sub_tmp = tmp_band[by:by + bh, bx:bx + bw]
                    sub_m = m[by:by + bh, bx:bx + bw]
                    cv2.convertScaleAbs(sub_ov, alpha=0.4, dst=sub_tmp)
                    cv2.add(
                        sub_tmp,
                        (color[0] * 0.6, color[1] * 0.6, color[2] * 0.6, 0.0),
                        dst=sub_tmp,
                    )
                    cv2.copyTo(sub_tmp, sub_m, sub_ov)
                    band_modified = True

            x1, y1 = int(bbox[0]), int(bbox[1])
            text = f'cls:{cls_id} {score:.2f}'
            ty = max(y1 - 8, 0)
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            tx0 = x1 - 4
            tx1 = x1 + tw + 4
            ty0 = ty - th - 4
            ty1 = ty + baseline + 4

            if band_h > 0 and ty1 > r0 and ty0 < r1:
                cv2.putText(
                    overlay_band, text, (x1, ty - r0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                )
                band_modified = True
            if ty0 < r0:
                above_texts.append((det_idx, text, x1, ty, color, tx0, tx1, ty0, ty1))
            if ty1 > r1:
                below_texts.append((det_idx, text, x1, ty, color, tx0, tx1, ty0, ty1))

        if band_modified:
            cv2.addWeighted(band_src, 0.55, overlay_band, 0.45, 0, dst=result[r0:r1])
        if above_texts:
            _blend_outside_texts(image, result, above_texts, 0, r0)
        if below_texts:
            _blend_outside_texts(image, result, below_texts, r1, h)

    for pts in all_smooth_pts:
        for i in range(len(pts) - 1):
            cv2.line(result, pts[i], pts[i + 1], (0, 0, 255), 3)
        for pt in pts:
            cv2.circle(result, pt, 4, (0, 255, 255), -1)

    cv2.polylines(result, roi_pts, True, (0, 255, 255), 2)

    return result

def _decode_ros_image_fast(msg, bridge):
    """rgb8/bgr8 ROS Image mesajlarını sıfır-kopya np.frombuffer görünümüyle açar."""
    enc = getattr(msg, 'encoding', '')
    if enc in ('rgb8', 'bgr8'):
        h = int(msg.height)
        w = int(msg.width)
        step = int(getattr(msg, 'step', 0) or (w * 3))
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
    return bridge.imgmsg_to_cv2(msg, 'bgr8'), 'bgr8'

def _compute_ui_timer_period(ui_max_fps) -> float:
    """Return steady-time Qt5 preview timer period in seconds (<= 0.0 means uncapped 0.016s)."""
    fps = float(ui_max_fps)
    if fps <= 0.0:
        return 0.016
    return max(0.016, 1.0 / fps)


# ─── ROS 2 DÜĞÜMÜ ──────────────────────────────────────

class LaneTestYuvNode(Node):
    def __init__(self):
        super().__init__('lane_test_node')
        self.bridge = CvBridge()

        # Varsayılan model yolu: model.onnx (gazebo.launch.py ile aynı)
        default_model = os.path.join(
            get_package_share_directory('araba'), 'models', 'onnx', 'model.onnx'
        )

        # Parametreler (launch'tan override edilebilir)
        self.camera_topic = self.declare_parameter('camera_topic', '/camera/image').value
        model_path        = self.declare_parameter('model_path', default_model).value
        self.show_window  = self.declare_parameter('show_window', False).value
        self.proc_width   = int(self.declare_parameter('proc_width', 0).value)
        self._onnx_threads = max(0, int(self.declare_parameter('onnx_threads', 0).value))
        self._min_infer_interval_s = max(
            0.0, float(self.declare_parameter('min_infer_interval_s', 0.0).value)
        )
        self._last_infer_mono = -float('inf')

        self._remote_host = str(self.declare_parameter('remote_host', '').value).strip()
        self._remote_port = int(self.declare_parameter('remote_port', 5555).value)
        self._remote_model = str(self.declare_parameter('remote_model', 'lane').value).strip() or 'lane'
        self._remote_timeout_s = float(self.declare_parameter('remote_timeout_s', 2.0).value)
        self._raw_out_fp16 = bool(self.declare_parameter('raw_out_fp16', True).value)
        self._gpu_provider = str(self.declare_parameter('gpu_provider', 'auto').value).strip() or 'auto'
        self._trt_fp16 = bool(self.declare_parameter('trt_fp16', True).value)
        self._npu_workers = max(1, min(3, int(self.declare_parameter('npu_workers', 2).value)))
        self._draw_scale = float(self.declare_parameter('draw_scale', 1.0).value)
        self._draw_scale = max(0.25, min(1.0, self._draw_scale))
        self._ui_max_fps = float(self.declare_parameter('ui_max_fps', 12.0).value)
        self._lane_mask_step = max(1, int(self.declare_parameter('lane_mask_step', 4).value))

        self._model_path = model_path
        self.session = None
        self.input_name = None
        self.output_names = []
        self.active_provider = 'CPUExecutionProvider'
        self.on_gpu = False
        self._remote = None
        self._remote_clients = []
        self._remote_state_lock = threading.Lock()
        self._remote_active = False
        self._remote_tag = ''
        self._wire_prefix = 'NPU-YUV'
        self._remote_retry_after = 0.0
        self._last_wire_kb = 0.0

        # Abonelik (BEST_EFFORT + KEEP_LAST depth=2: tek kare NPU sıçramasını sönümler, gecikme biriktirmez)
        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.sub_image = self.create_subscription(
            Image, self.camera_topic, self.image_callback, camera_qos
        )

        # Yayıncılar
        self.pub_pts = self.create_publisher(
            Float32MultiArray, '/perception/center_pts', 10
        )
        self.pub_debug_img = self.create_publisher(
            Image, '/perception/debug_image', 10
        )
        # Ego-şerit maskesi (mono8, 0/255) — lidar_obstacle_node'un kamera kapısı
        # bunu kullanır: engelin zemin noktası maskede değilse "şerit dışı" oyu verir
        lane_mask_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.pub_lane_mask = self.create_publisher(
            Image, '/perception/lane_mask', lane_mask_qos
        )

        self._smooth_state = {}   # {y: cx} kareler arası hat yumuşatma durumu

        # Uzak Host NPU/GPU veya Yerel ONNX Başlatma
        if self._remote_host:
            self._remote = YuvNpuClient(
                host=self._remote_host,
                port=self._remote_port,
                timeout_s=self._remote_timeout_s,
                raw_out_fp16=self._raw_out_fp16,
            )
            self._remote_clients = [self._remote]
            try:
                info = self._remote.ping()
                models_meta = info.get('models', {})
                ops = set(info.get('ops', []))
                if not ({'infer_lane_yuv', 'infer_lane_rgb', 'infer_rgb_u8'} & ops):
                    raise RuntimeError(
                        "Sunucu 'infer_lane_yuv', 'infer_lane_rgb' veya 'infer_rgb_u8' desteklemiyor"
                    )
                if self._remote_model not in models_meta:
                    raise RuntimeError(
                        f"Sunucuda '{self._remote_model}' modeli yok (mevcut: {sorted(models_meta)})"
                    )
                prov = str(models_meta[self._remote_model].get('provider', ''))
                has_yuv = 'infer_lane_yuv' in ops
                self._wire_prefix = 'NPU-YUV' if has_yuv else 'NPU-YUV-FB'
                self._remote_active = True
                self._remote_tag = short_provider_tag(prov, self._wire_prefix)
                self.active_provider = prov or 'RemoteNPU'
                if self._npu_workers > 1 and self._remote.supports_compact_lane_yuv:
                    for wi in range(1, self._npu_workers):
                        extra = YuvNpuClient(
                            host=self._remote_host,
                            port=self._remote_port,
                            timeout_s=self._remote_timeout_s,
                            raw_out_fp16=self._raw_out_fp16,
                        )
                        try:
                            einfo = extra.ping()
                            eops = set(einfo.get('ops', []))
                            emodels = einfo.get('models', {})
                            if 'infer_lane_yuv' not in eops or self._remote_model not in emodels:
                                raise RuntimeError(f'worker {wi} ping missing infer_lane_yuv/model')
                            self._remote_clients.append(extra)
                        except Exception as e_extra:
                            try:
                                extra.close()
                            except Exception:
                                pass
                            self.get_logger().warn(
                                f'Ek NPU worker {wi} açılamadı ({e_extra}); '
                                f'{len(self._remote_clients)} worker ile devam ediliyor.'
                            )
                            break
                self.get_logger().info(
                    f'✅ Uzak YUV NPU aktif: {self._remote_host}:{self._remote_port} '
                    f'model={self._remote_model} ({self._remote_tag}) '
                    f'workers={len(self._remote_clients)}'
                )
                if not has_yuv:
                    self._warn_missing_yuv(f'ops={sorted(ops)}')
            except Exception as e:
                self._remote_active = False
                self._remote_retry_after = time.monotonic() + 5.0
                self.get_logger().warn(
                    f'Uzak NPU erişilemedi ({self._remote_host}:{self._remote_port}: {e}); '
                    f'yerel ONNX oturumuna düşülüyor.'
                )
                self._ensure_local_session()
        else:
            self._ensure_local_session()

        # ── FPS / zamanlama ölçümü ──
        self._fps = 0.0
        self._last_cb = None
        self._wall_fps = 0.0
        self._last_cb_wall = None
        self._frame_count = 0
        self._lane_mask_buf = None
        self._last_draw_ms = 0.0
        self._last_srv_ms = 0.0
        self._last_srv_parts = (0.0, 0.0, 0.0)
        self._last_mask_count = 0

        # OpenCV'nin varsayılan 8-thread havuzunun Gazebo + 12 ROS düğümüyle
        # futex/GIL çekişmesine girmesini önle (3 aşamalı pipeline zaten paralel).
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass

        # ── 3 aşamalı asenkron pipeline (NPU RPC / post+publish / ana-thread Qt5 UI) ──
        # 1) image_callback (ana thread): zero-copy + 640x640 YUV420p ön-kodlama -> _pending_item
        # 2) _npu_thread: yalnızca NPU RPC (veya yerel ONNX) -> _post_item (sonraki RPC'ye hemen döner)
        # 3) _post_thread: extract_center_points + pub_lane_mask + pub_pts -> _latest_ui
        # 4) _ui_timer (ana thread, ~62Hz): Qt5 güvenli draw_results + imshow + waitKey(1)
        self._async_enabled = True
        self._stop_event = threading.Event()
        self._pending_cond = threading.Condition()
        self._pending_item = None
        self._in_seq = 0
        self._post_cond = threading.Condition()
        self._post_item = None
        self._last_post_seq = 0
        self._ui_lock = threading.Lock()
        self._latest_ui = None
        self._last_ui_pump_mono = time.monotonic()

        if self.show_window:
            cv2.namedWindow('Serit Tespit (lane_test)', cv2.WINDOW_NORMAL)

        self._ui_timer = self.create_timer(
            _compute_ui_timer_period(self._ui_max_fps),
            self._ui_timer_callback,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )
        self._post_thread = threading.Thread(
            target=self._post_loop, name='lane_post_worker', daemon=True
        )
        self._npu_threads = []
        n_workers = max(1, len(self._remote_clients))
        for wi in range(n_workers):
            wc = self._remote_clients[wi] if wi < len(self._remote_clients) else self._remote
            th = threading.Thread(
                target=self._npu_loop,
                args=(wi, wc),
                name='lane_npu_worker' if wi == 0 else f'lane_npu_worker_{wi}',
                daemon=True,
            )
            self._npu_threads.append(th)
        self._npu_thread = self._npu_threads[0]
        self._worker_thread = self._npu_thread  # backward-compat attr alias
        self._post_thread.start()
        for th in self._npu_threads:
            th.start()

    def _warn_missing_yuv(self, detail: str) -> None:
        self.get_logger().warn(
            f'Mac NPU sunucusu YUV op (infer_lane_yuv) desteklemiyor ({detail}); '
            f'yedek modda ({self._wire_prefix}) çalışılıyor. '
            f'Mac tarafında mac_npu_yuv_server.py başlatın.',
            throttle_duration_sec=10.0,
        )

    def _ensure_local_session(self):
        if self.session is not None:
            return
        self.session, self.active_provider = create_session(
            self._model_path,
            logger=self.get_logger(),
            mode=self._gpu_provider,
            fp16=self._trt_fp16,
            threads=self._onnx_threads,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.on_gpu = self.active_provider in GPU_PROVIDERS
        self.get_logger().info(
            f'✅ Yerel ONNX Model yüklendi ({self._model_path}). '
            f'Aktif provider: {self.active_provider} ({short_label(self.active_provider)})'
        )

    def _backend_label(self) -> str:
        if self._remote_active and self._remote_tag:
            return self._remote_tag
        return short_label(getattr(self, 'active_provider', 'CPUExecutionProvider'))

    def destroy_node(self):
        stop_ev = getattr(self, '_stop_event', None)
        if stop_ev is not None:
            stop_ev.set()
        ui_timer = getattr(self, '_ui_timer', None)
        if ui_timer is not None:
            try:
                self.destroy_timer(ui_timer)
            except Exception:
                pass
            self._ui_timer = None
        cond = getattr(self, '_pending_cond', None)
        if cond is not None:
            with cond:
                self._pending_item = None
                cond.notify_all()
        post_cond = getattr(self, '_post_cond', None)
        if post_cond is not None:
            with post_cond:
                self._post_item = None
                post_cond.notify_all()
        clients = list(getattr(self, '_remote_clients', None) or [])
        if self._remote is not None and self._remote not in clients:
            clients.append(self._remote)
        npu_threads = list(getattr(self, '_npu_threads', None) or [])
        if not npu_threads:
            npu_t = getattr(self, '_npu_thread', None) or getattr(self, '_worker_thread', None)
            if npu_t is not None:
                npu_threads = [npu_t]
        for th in npu_threads:
            if th.is_alive():
                th.join(timeout=0.5)
        if any(th.is_alive() for th in npu_threads):
            for cl in clients:
                try:
                    cl.close()
                except Exception:
                    pass
            for th in npu_threads:
                if th.is_alive():
                    th.join(timeout=1.5)
        post_t = getattr(self, '_post_thread', None)
        if post_t is not None and post_t.is_alive():
            post_t.join(timeout=1.0)
        for cl in clients:
            try:
                cl.close()
            except Exception:
                pass
        return super().destroy_node()

    def _draw_hud(self, img, infer_ms, post_ms, draw_ms, *, fps=None, wall_fps=None, wire_kb=None, dev=None):
        """Sol üst köşeye FPS + aşama süreleri + NPU/GPU/CPU rozeti yazar."""
        dev_str = self._backend_label() if dev is None else dev
        sim_fps = self._fps if fps is None else fps
        w_fps = self._wall_fps if wall_fps is None else wall_fps
        w_kb = self._last_wire_kb if wire_kb is None else wire_kb
        infer_line = (
            f'infer: {infer_ms:4.0f} ms  ({w_kb:.0f} KB)'
            if w_kb > 0.0
            else f'infer: {infer_ms:4.0f} ms'
        )
        lines = [
            f'FPS: {sim_fps:.1f} ({w_fps:.1f}r) [{dev_str}]',
            infer_line,
            f'post : {post_ms:4.0f} ms',
            f'draw : {draw_ms:4.0f} ms',
        ]
        y = 26
        for i, ln in enumerate(lines):
            scale = 0.8 if i == 0 else 0.55
            cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), 1, cv2.LINE_AA)
            y += 26 if i == 0 else 20

    def _now_s(self) -> float:
        if getattr(self, '_clock', None) is not None:
            return self.get_clock().now().nanoseconds * 1e-9
        return time.monotonic()

    def _render_debug_item(self, ui_item) -> float:
        """Yalnızca ana thread'de çağrılır (Qt5 imshow/waitKey güvenliği)."""
        (
            frame, frame_enc, bgr_frame, bboxes, scores, masks, class_ids,
            all_smooth_pts, lane_mask, masks_are_proto,
            infer_ms, post_ms, sim_fps, wall_fps, wire_kb, dev_label,
        ) = ui_item
        need_debug = self.show_window or self.pub_debug_img.get_subscription_count() > 0
        if not need_debug:
            return 0.0

        orig_h, orig_w = frame.shape[:2]
        t2 = time.perf_counter()
        ds = self._draw_scale
        if ds < 0.99:
            dw = max(1, int(round(orig_w * ds)))
            dh = max(1, int(round(orig_h * ds)))
            src_for_draw = bgr_frame if bgr_frame is not None else frame
            draw_img = cv2.resize(src_for_draw, (dw, dh), interpolation=cv2.INTER_LINEAR)
            if bgr_frame is None and frame_enc == 'rgb8':
                draw_img = cv2.cvtColor(draw_img, cv2.COLOR_RGB2BGR)
            draw_bboxes = (
                (np.asarray(bboxes, dtype=np.float32) * ds).astype(int)
                if len(bboxes) > 0
                else bboxes
            )
            draw_pts = [
                [(int(round(px * ds)), int(round(py * ds))) for (px, py) in pts]
                for pts in all_smooth_pts
            ]
            debug_frame = draw_results(
                draw_img, draw_bboxes, scores, masks, class_ids, draw_pts,
                masks_are_proto_u8=masks_are_proto,
            )
        else:
            if bgr_frame is None:
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            debug_frame = draw_results(
                bgr_frame, bboxes, scores, masks, class_ids, all_smooth_pts,
                precomputed_cls0=lane_mask,
                masks_are_proto_u8=masks_are_proto,
            )
        draw_ms = (time.perf_counter() - t2) * 1000.0
        self._last_draw_ms = draw_ms

        self._draw_hud(
            debug_frame, infer_ms, post_ms, draw_ms,
            fps=sim_fps, wall_fps=wall_fps, wire_kb=wire_kb, dev=dev_label,
        )

        if self.show_window:
            cv2.imshow('Serit Tespit (lane_test)', debug_frame)
            cv2.waitKey(1)
            self._last_ui_pump_mono = time.monotonic()

        if self.pub_debug_img.get_subscription_count() > 0:
            try:
                debug_msg = self.bridge.cv2_to_imgmsg(debug_frame, 'bgr8')
                self.pub_debug_img.publish(debug_msg)
            except Exception as e:
                self.get_logger().error(f'Debug görüntü yayınlama hatası: {e}')

        return draw_ms

    def _ui_timer_callback(self):
        """Ana thread Qt5 UI zamanlayıcısı: yeni sonuç varsa çizer ve gösterir."""
        if getattr(self, '_stop_event', None) is not None and self._stop_event.is_set():
            return
        with self._ui_lock:
            ui_item = self._latest_ui
            self._latest_ui = None
        if ui_item is None:
            if self.show_window and (time.monotonic() - self._last_ui_pump_mono) >= 0.1:
                cv2.waitKey(1)
                self._last_ui_pump_mono = time.monotonic()
            return
        self._render_debug_item(ui_item)

    def _run_inference(
        self,
        msg_header,
        frame,
        frame_enc,
        yuv_bytes=None,
        client=None,
        allow_local_fallback=True,
    ):
        """Aşama 1 (NPU thread): yalnızca uzak NPU RPC veya yerel ONNX çıkarımı."""
        orig_h, orig_w = frame.shape[:2]
        bgr_frame = frame if frame_enc == 'bgr8' else None
        active_client = self._remote if client is None else client
        state_lock = getattr(self, '_remote_state_lock', None)

        t0 = time.perf_counter()
        used_remote = False
        masks_are_proto = False
        srv_ms = 0.0
        srv_parts = (0.0, 0.0, 0.0)
        wire_kb = 0.0
        now_m = time.monotonic()
        if state_lock is not None:
            with state_lock:
                try_remote = active_client is not None and (
                    self._remote_active or (allow_local_fallback and now_m >= self._remote_retry_after)
                )
        else:
            try_remote = active_client is not None and (
                self._remote_active or (allow_local_fallback and now_m >= self._remote_retry_after)
            )
        if try_remote:
            try:
                bboxes, scores, masks, class_ids, meta = active_client.infer_lane_frame(
                    frame,
                    conf_thresh=CONF_THRESH,
                    iou_thresh=0.85,
                    max_masks=8,
                    model=self._remote_model,
                    legacy_cv2_nms=False,
                    input_encoding=frame_enc,
                    yuv_bytes=yuv_bytes,
                    raw_proto_masks=True,
                )
                bboxes, scores, masks, class_ids = _per_class_nms_xyxy(
                    bboxes, scores, masks, class_ids, iou_thresh=0.45,
                )
                masks_are_proto = (meta.get('masks_encoding') == 'proto_u8')
                srv_inf_ms = float(meta.get('infer_ms', 0.0))
                srv_dec_ms = float(meta.get('decode_ms', 0.0))
                srv_post_ms = float(meta.get('post_ms', 0.0))
                srv_ms = srv_inf_ms + srv_dec_ms + srv_post_ms
                srv_parts = (srv_inf_ms, srv_dec_ms, srv_post_ms)
                wire_kb = (meta['req_bytes'] + meta['resp_bytes']) / 1024.0
                self._last_wire_kb = wire_kb
                mode = str(meta.get('mode', ''))
                prefix = 'NPU-YUV' if mode == 'yuv_compact' else 'NPU-YUV-FB'
                tag = short_provider_tag(meta['provider'], prefix)
                if state_lock is not None:
                    with state_lock:
                        reconnected = not self._remote_active
                        self._wire_prefix = prefix
                        self._remote_active = True
                        self._remote_tag = tag
                else:
                    reconnected = not self._remote_active
                    self._wire_prefix = prefix
                    self._remote_active = True
                    self._remote_tag = tag
                if reconnected:
                    self.get_logger().info(f'✅ Uzak YUV NPU bağlantısı kuruldu: {tag}')
                    pcond = getattr(self, '_pending_cond', None)
                    if pcond is not None:
                        with pcond:
                            pcond.notify_all()
                if mode != 'yuv_compact':
                    self._warn_missing_yuv(f'mode={mode}')
                used_remote = True
            except Exception as e:
                if getattr(self, '_stop_event', None) is not None and self._stop_event.is_set():
                    return None
                if state_lock is not None:
                    with state_lock:
                        self._remote_active = False
                        self._remote_retry_after = time.monotonic() + 5.0
                else:
                    self._remote_active = False
                    self._remote_retry_after = time.monotonic() + 5.0
                self.get_logger().warn(
                    f'Uzak NPU hatası ({e}); yerel ONNX oturumuna düşülüyor.',
                    throttle_duration_sec=5.0,
                )

        if not used_remote:
            if not allow_local_fallback:
                return None
            if getattr(self, '_stop_event', None) is not None and self._stop_event.is_set():
                return None
            try:
                self._ensure_local_session()
                inp = preprocess(frame, input_encoding=frame_enc)
                ort_outs = self.session.run(self.output_names, {self.input_name: inp})
                wire_kb = 0.0
                self._last_wire_kb = 0.0
                bboxes, scores, masks, class_ids = postprocess(ort_outs, orig_w, orig_h)
            except Exception as e:
                self.get_logger().error(f'ONNX çıkarım hatası: {e}')
                return None

        infer_ms = (time.perf_counter() - t0) * 1000.0
        self._last_srv_ms = srv_ms
        self._last_srv_parts = srv_parts
        self._last_mask_count = len(masks)
        return (
            msg_header, frame, frame_enc, bgr_frame,
            bboxes, scores, masks, class_ids, masks_are_proto,
            infer_ms, srv_ms, wire_kb, self._backend_label(), srv_parts,
        )

    def _run_postprocess_and_publish(self, infer_item, inline_ui=False):
        """Aşama 2 (post thread): extract_center_points + ROS publish + UI handoff."""
        if len(infer_item) == 14:
            (
                msg_header, frame, frame_enc, bgr_frame,
                bboxes, scores, masks, class_ids, masks_are_proto,
                infer_ms, srv_ms, wire_kb, dev_label, srv_parts,
            ) = infer_item
        else:
            (
                msg_header, frame, frame_enc, bgr_frame,
                bboxes, scores, masks, class_ids, masks_are_proto,
                infer_ms, srv_ms, wire_kb, dev_label,
            ) = infer_item
            srv_parts = getattr(self, '_last_srv_parts', (0.0, 0.0, 0.0))

        # ── Gerçek FPS: ardışık işlenen kareler arası süreden EMA (sim saati + duvar saati) ──
        t_start = self._now_s()
        if self._last_cb is not None:
            dt = t_start - self._last_cb
            if dt > 0:
                inst = 1.0 / dt
                self._fps = inst if self._fps == 0.0 else 0.9 * self._fps + 0.1 * inst
        self._last_cb = t_start

        t_wall = time.monotonic()
        if self._last_cb_wall is not None:
            dt_w = t_wall - self._last_cb_wall
            if dt_w > 0:
                inst_w = 1.0 / dt_w
                self._wall_fps = inst_w if self._wall_fps == 0.0 else 0.9 * self._wall_fps + 0.1 * inst_w
        self._last_cb_wall = t_wall

        # ── 2) Merkez nokta çıkarımı (Desktop V2-2 ile birebir) ──
        t1 = time.perf_counter()
        prev_smooth = self._smooth_state
        all_smooth_pts, next_smooth_state, lane_mask = extract_center_points(
            frame, masks, class_ids, prev_smooth,
            masks_are_proto_u8=masks_are_proto,
        )
        ui_bboxes, ui_scores, ui_masks, ui_class_ids = bboxes, scores, masks, class_ids
        ui_masks_are_proto = masks_are_proto

        # Konili bölgede YOLO cls:0 tamamen düşerse (veya < MIN_POINTS_FIT kırpıntı verirse)
        # yalnızca koni mevcutken beyaz şerit çizgilerinden ego-şerit maskesini kurtar
        n_yolo_pts = len(all_smooth_pts[0]) if all_smooth_pts else 0
        if n_yolo_pts < MIN_POINTS_FIT:
            fb_mask, fb_bbox = fallback_lane_mask_from_markings(frame, frame_enc=frame_enc)
            if fb_mask is not None:
                fb_pts, fb_smooth, fb_lane_mask = extract_center_points(
                    frame, [fb_mask], np.array([0], dtype=int), prev_smooth,
                    masks_are_proto_u8=False,
                )
                if fb_pts and len(fb_pts[0]) >= MIN_POINTS_FIT:
                    all_smooth_pts = fb_pts
                    next_smooth_state = fb_smooth
                    lane_mask = fb_lane_mask
                    orig_h, orig_w = frame.shape[:2]
                    non0 = [i for i, c in enumerate(class_ids) if int(c) != 0]
                    keep_b = [list(bboxes[i]) for i in non0]
                    keep_s = [float(scores[i]) for i in non0]
                    keep_c = [int(class_ids[i]) for i in non0]
                    if masks_are_proto:
                        keep_m = [
                            cv2.resize(masks[i], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 127
                            for i in non0
                        ]
                    else:
                        keep_m = [masks[i] for i in non0]
                    keep_b.append(fb_bbox)
                    keep_s.append(1.0)
                    keep_c.append(0)
                    keep_m.append(fb_mask)
                    ui_bboxes = np.asarray(keep_b, dtype=int)
                    ui_scores = np.asarray(keep_s, dtype=np.float32)
                    ui_class_ids = np.asarray(keep_c, dtype=int)
                    ui_masks = keep_m
                    ui_masks_are_proto = False

        self._smooth_state = next_smooth_state
        post_ms = (time.perf_counter() - t1) * 1000.0

        if getattr(self, '_stop_event', None) is not None and self._stop_event.is_set():
            return

        # ── Ego-şerit maskesini yayınla (kamera yol-içi kapısı için) ──
        if lane_mask is not None:
            try:
                step = max(1, int(getattr(self, '_lane_mask_step', 4)))
                sub_mask = lane_mask[::step, ::step] if step > 1 else lane_mask
                mh, mw = sub_mask.shape
                if self._lane_mask_buf is None or self._lane_mask_buf.shape != (mh, mw):
                    self._lane_mask_buf = np.empty((mh, mw), dtype=np.uint8)
                np.multiply(sub_mask, np.uint8(255), out=self._lane_mask_buf)
                mask_msg = Image()
                mask_msg.header = msg_header
                mask_msg.height = int(mh)
                mask_msg.width = int(mw)
                mask_msg.encoding = 'mono8'
                mask_msg.step = int(mw)
                mask_msg.data = self._lane_mask_buf.tobytes()
                self.pub_lane_mask.publish(mask_msg)
            except Exception:
                pass

        # ── Noktaları publish et (Otonom sürüş için) ────────────────────
        msg_pts = Float32MultiArray()
        if len(all_smooth_pts) > 0 and len(all_smooth_pts[0]) > 0:
            msg_pts.data = [float(coord) for pt in all_smooth_pts[0] for coord in pt]
        else:
            msg_pts.data = []
        self.pub_pts.publish(msg_pts)

        # ── 3) Debug görseli: çiz + HUD + göster (ana thread'e devredilir) ──
        need_debug = self.show_window or self.pub_debug_img.get_subscription_count() > 0
        draw_ms = float(getattr(self, '_last_draw_ms', 0.0)) if need_debug else 0.0
        if need_debug:
            ui_item = (
                frame, frame_enc, bgr_frame, ui_bboxes, ui_scores, ui_masks, ui_class_ids,
                all_smooth_pts, lane_mask, ui_masks_are_proto,
                infer_ms, post_ms, self._fps, self._wall_fps, wire_kb,
                dev_label,
            )
            if inline_ui:
                draw_ms = self._render_debug_item(ui_item)
            else:
                with self._ui_lock:
                    self._latest_ui = ui_item

        # ── Periyodik konsol tanısı (her ~30 karede bir) ──
        self._frame_count += 1
        if self._frame_count % 30 == 0:
            si, sd, sp = srv_parts
            self.get_logger().info(
                f'[{dev_label}] FPS={self._fps:.1f} (wall={self._wall_fps:.1f}) | '
                f'infer={infer_ms:.1f}ms (srv={srv_ms:.1f}ms [inf={si:.1f} dec={sd:.1f} sp={sp:.1f}] k={len(masks)})  '
                f'post={post_ms:.1f}ms  draw={draw_ms:.1f}ms  '
                f'wire={wire_kb:.1f}KB'
            )

    def _npu_loop(self, worker_idx=0, client=None):
        """NPU RPC iş parçacığı; sonucu sıralama korumasıyla _post_thread'e devredip hemen sonraki RPC'ye başlar."""
        while not self._stop_event.is_set():
            with self._pending_cond:
                while (
                    (self._pending_item is None or (worker_idx != 0 and not self._remote_active))
                    and not self._stop_event.is_set()
                ):
                    self._pending_cond.wait(timeout=0.1)
                if self._stop_event.is_set():
                    break
                item = self._pending_item
                self._pending_item = None
            if item is None:
                continue
            if len(item) == 5:
                seq, msg_header, frame, frame_enc, yuv_bytes = item
            else:
                seq = None
                msg_header, frame, frame_enc, yuv_bytes = item
            try:
                infer_item = self._run_inference(
                    msg_header,
                    frame,
                    frame_enc,
                    yuv_bytes=yuv_bytes,
                    client=client,
                    allow_local_fallback=(worker_idx == 0),
                )
            except Exception as e:
                if not self._stop_event.is_set():
                    self.get_logger().error(f'Şerit NPU worker hatası: {e}')
                continue
            if infer_item is None or self._stop_event.is_set():
                continue
            post_cond = getattr(self, '_post_cond', None)
            if post_cond is not None:
                with post_cond:
                    last_seq = getattr(self, '_last_post_seq', 0)
                    if seq is None or seq > last_seq:
                        if seq is not None:
                            self._last_post_seq = seq
                        self._post_item = (seq, infer_item)
                        post_cond.notify()
            else:
                self._run_postprocess_and_publish(infer_item, inline_ui=False)

    def _post_loop(self):
        """Arka plan merkez-nokta + publish iş parçacığı (Qt5/GUI çağrısı YAPMAZ)."""
        while not self._stop_event.is_set():
            with self._post_cond:
                while self._post_item is None and not self._stop_event.is_set():
                    self._post_cond.wait(timeout=0.1)
                if self._stop_event.is_set():
                    break
                item = self._post_item
                self._post_item = None
            if item is None:
                continue
            if len(item) == 2 and (item[0] is None or isinstance(item[0], int)):
                infer_item = item[1]
            else:
                infer_item = item
            try:
                self._run_postprocess_and_publish(infer_item, inline_ui=False)
            except Exception as e:
                if not self._stop_event.is_set():
                    self.get_logger().error(f'Şerit postprocess worker hatası: {e}')

    def _worker_loop(self):
        """Geriye dönük uyumluluk sarmalayıcısı (tek iş parçacığı bekleyen testler için)."""
        self._npu_loop()

    def _process_frame(self, msg_header, frame, frame_enc, yuv_bytes=None, inline_ui=False):
        infer_item = self._run_inference(msg_header, frame, frame_enc, yuv_bytes=yuv_bytes)
        if infer_item is not None:
            self._run_postprocess_and_publish(infer_item, inline_ui=inline_ui)

    def image_callback(self, msg):
        min_interval = float(getattr(self, '_min_infer_interval_s', 0.0))
        if min_interval > 0.0:
            now_m = time.monotonic()
            if (now_m - self._last_infer_mono) < min_interval:
                return
            self._last_infer_mono = now_m

        try:
            frame, frame_enc = _decode_ros_image_fast(msg, self.bridge)
        except Exception as e:
            self.get_logger().error(f'Görüntü dönüşüm hatası: {e}')
            return

        if self.proc_width > 0 and frame.shape[1] > self.proc_width:
            scale = self.proc_width / frame.shape[1]
            frame = cv2.resize(
                frame, (self.proc_width, int(round(frame.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )

        if not getattr(self, '_async_enabled', False):
            self._process_frame(msg.header, frame, frame_enc, yuv_bytes=None, inline_ui=True)
            return

        # Bir önceki NPU RPC Mac'te sürerken gelen karenin 640x640 YUV420p kodlamasını hemen yap
        yuv_bytes = None
        if (
            self._remote is not None
            and self._remote_active
            and getattr(self._remote, 'supports_compact_lane_yuv', False)
        ):
            try:
                yuv_bytes = _prepare_yuv_i420_640(frame, input_encoding=frame_enc)
            except Exception:
                yuv_bytes = None

        with self._pending_cond:
            seq = getattr(self, '_in_seq', 0) + 1
            self._in_seq = seq
            self._pending_item = (seq, msg.header, frame, frame_enc, yuv_bytes)
            if self._remote_active:
                self._pending_cond.notify()
            else:
                self._pending_cond.notify_all()


def main(args=None):
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    try:
        node = LaneTestYuvNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if getattr(node, 'show_window', False):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
