"""NVIDIA GPU ONNX Runtime oturum yardımcısı: TensorRT(FP16) -> CUDA -> CPU."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import onnxruntime as ort

GPU_PROVIDERS = ("TensorrtExecutionProvider", "CUDAExecutionProvider")


def _preload() -> None:
    """ONNX Runtime >= 1.21 CUDA/cuDNN/TensorRT DLL ön yüklemesini güvenli şekilde çağır."""
    fn = getattr(ort, "preload_dlls", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass


def _provider_lists(mode: str, fp16: bool, cache_dir: str) -> list[list[Any]]:
    """Seçilen moda ve mevcut sağlayıcılara göre aday provider listelerini döndür."""
    avail = set(ort.get_available_providers())
    trt = (
        "TensorrtExecutionProvider",
        {
            "device_id": 0,
            "trt_fp16_enable": bool(fp16),
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": cache_dir,
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": cache_dir,
        },
    )
    cuda = (
        "CUDAExecutionProvider",
        {
            "device_id": 0,
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "do_copy_in_default_stream": True,
            "arena_extend_strategy": "kNextPowerOfTwo",
        },
    )
    lists: list[list[Any]] = []
    if (
        mode in ("auto", "tensorrt")
        and "TensorrtExecutionProvider" in avail
        and "CUDAExecutionProvider" in avail
    ):
        lists.append([trt, cuda, "CPUExecutionProvider"])
    if mode in ("auto", "tensorrt", "cuda") and "CUDAExecutionProvider" in avail:
        lists.append([cuda, "CPUExecutionProvider"])
    lists.append(["CPUExecutionProvider"])
    return lists


def create_session(
    model_path: str,
    logger: Any = None,
    mode: str = "auto",
    fp16: bool = True,
    threads: int = 0,
    cache_dir: str = "~/.cache/deos_trt",
    warmup: bool = True,
) -> tuple[ort.InferenceSession, str]:
    """ONNX Runtime oturumu açar; GPU kullanılmazsa belirgin uyarı basar."""
    log_i = getattr(logger, "info", print) if logger is not None else print
    log_w = (
        getattr(logger, "warn", None) or getattr(logger, "warning", print)
        if logger is not None
        else print
    )

    mode = (mode or "auto").strip().lower() or "auto"
    base_cache_dir = os.path.expanduser(cache_dir)
    model_stem = os.path.splitext(os.path.basename(model_path))[0] or "default"
    model_cache_dir = os.path.join(base_cache_dir, model_stem)
    os.makedirs(model_cache_dir, exist_ok=True)
    _preload()

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    lists = (
        [["CPUExecutionProvider"]]
        if mode == "cpu"
        else _provider_lists(mode, fp16, model_cache_dir)
    )

    sess: ort.InferenceSession | None = None
    active = "CPUExecutionProvider"
    last_err: Exception | None = None
    for pl in lists:
        try:
            cand = ort.InferenceSession(model_path, sess_options=so, providers=pl)
            cand_active = cand.get_providers()[0]
            if warmup:
                inp = cand.get_inputs()[0]
                shape = [
                    d if isinstance(d, int) and d > 0 else (1 if i == 0 else (3 if i == 1 else 640))
                    for i, d in enumerate(inp.shape)
                ]
                t0 = time.perf_counter()
                if cand_active == "TensorrtExecutionProvider":
                    log_i(
                        "[gpu] TensorRT motoru hazırlanıyor (ilk çalıştırmada birkaç dakika sürebilir, "
                        "sonraki açılışlarda önbellekten yüklenir)..."
                    )
                dummy = np.zeros(shape, dtype=np.float32)
                for _ in range(3):
                    cand.run(None, {inp.name: dummy})
                log_i(
                    f"[gpu] {os.path.basename(model_path)} aktif={cand_active} "
                    f"warmup={(time.perf_counter() - t0) * 1000.0:.0f}ms"
                )
            sess = cand
            active = cand_active
            break
        except Exception as exc:
            last_err = exc
            names = [p if isinstance(p, str) else p[0] for p in pl]
            log_w(f"[gpu] provider listesi başarısız {names}: {exc}")

    if sess is None:
        raise RuntimeError(f"ONNX oturumu açılamadı: {last_err}")

    if mode != "cpu" and active not in GPU_PROVIDERS:
        log_w(
            f"[gpu] ⚠ GPU KULLANILMIYOR (aktif={active}, mevcut={ort.get_available_providers()}). "
            "onnxruntime-gpu / CUDA / cuDNN kurulumunu kontrol edin."
        )

    return sess, active


def short_label(active: str) -> str:
    """Aktif ONNX Runtime sağlayıcısı için kısa HUD etiketi döndür."""
    return {
        "TensorrtExecutionProvider": "GPU:TRT",
        "CUDAExecutionProvider": "GPU:CUDA",
    }.get(active, "CPU")
