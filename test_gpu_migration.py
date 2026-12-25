#!/usr/bin/env python3
"""Tests for sim_deosv2: gpu_session, node GPU wiring, async local inference, launch config, and server fixes."""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_ONNX_CANDIDATES = (
    _THIS_DIR / "ros2_ws" / "src" / "araba" / "scripts" / "onnx",
    _THIS_DIR.parent
    / "Entegrasyon"
    / "simulation_architecture-1_yuv23"
    / "simulation_architecture-main-arch"
    / "src"
    / "araba"
    / "scripts"
    / "onnx",
    _THIS_DIR.parent
    / "Entegrasyon"
    / "simulation_architecture-1"
    / "simulation_architecture-main-arch"
    / "src"
    / "araba"
    / "scripts"
    / "onnx",
)
_ONNX_DIR = next((p for p in _ONNX_CANDIDATES if p.is_dir()), _ONNX_CANDIDATES[-1])
_DET_ONNX = _ONNX_DIR / "detection.onnx"
_LANE_ONNX = _ONNX_DIR / "model.onnx"

if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import gpu_session  # noqa: E402
import mac_npu_yuv_server  # noqa: E402


class _CaptureLogger:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warns: list[str] = []

    def info(self, msg: str) -> None:
        self.infos.append(msg)

    def warn(self, msg: str) -> None:
        self.warns.append(msg)


class _DummyIO:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _FakeSession:
    def __init__(
        self,
        active_provider: str,
        shape: list[Any] | None = None,
        run_error: Exception | None = None,
    ) -> None:
        self._active = active_provider
        self._shape = shape if shape is not None else [1, 3, 640, 640]
        self._run_error = run_error
        self.run_calls: list[tuple[Any, dict[str, Any]]] = []

    def get_providers(self) -> list[str]:
        return [self._active]

    def get_inputs(self) -> list[_DummyIO]:
        return [_DummyIO("images", self._shape)]

    def get_outputs(self) -> list[_DummyIO]:
        return [_DummyIO("output0", [1, 33, 8400])]

    def run(self, output_names: Any, feed: dict[str, Any]) -> list[np.ndarray]:
        self.run_calls.append((output_names, feed))
        if self._run_error is not None:
            raise self._run_error
        return [np.zeros((1, 33, 8400), dtype=np.float32)]


def _load_launch_module():
    launch_path = _THIS_DIR / "sim_deosv2.launch.py"
    spec = importlib.util.spec_from_file_location("sim_deosv2_launch_test", launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_post_spawn_cmds(launch_mod, overrides: dict[str, str] | None = None):
    from launch import LaunchContext
    from launch.actions import ExecuteProcess, OpaqueFunction, RegisterEventHandler

    ld = launch_mod.generate_launch_description()
    ctx = LaunchContext()
    for arg in ld.get_launch_arguments():
        ctx.launch_configurations[arg.name] = (
            "".join(p.perform(ctx) for p in arg.default_value) if arg.default_value else ""
        )
    if overrides:
        ctx.launch_configurations.update(overrides)

    opaque = next(e for e in ld.entities if isinstance(e, OpaqueFunction))
    spawn_entities = opaque.visit(ctx)
    reg = next(e for e in spawn_entities if isinstance(e, RegisterEventHandler))
    post_actions = reg.describe_conditional_sub_entities()[0][1]

    cmds: dict[str, list[str]] = {}
    gz_cmds: list[list[str]] = []
    for act in post_actions:
        if type(act) is ExecuteProcess:
            first_two = ["".join(p.perform(ctx) for p in part) for part in act.cmd[:2]]
            full_cmd = ["".join(p.perform(ctx) for p in part) for part in act.cmd]
            if len(first_two) >= 2 and first_two[0] == "python3":
                cmds[os.path.basename(first_two[1])] = full_cmd
            elif first_two == ["gz", "service"]:
                gz_cmds.append(full_cmd)
    return ld, ctx, cmds, gz_cmds


# ─── 1. gpu_session._provider_lists ────────────────────────────────────────────


def test_provider_lists_all_modes_and_cuda_only(monkeypatch: pytest.MonkeyPatch) -> None:
    both = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(gpu_session.ort, "get_available_providers", lambda: both)

    auto_fp16 = gpu_session._provider_lists("auto", True, "/tmp/cache")
    assert len(auto_fp16) == 3
    assert auto_fp16[0][0][0] == "TensorrtExecutionProvider"
    assert auto_fp16[0][0][1]["trt_fp16_enable"] is True
    assert auto_fp16[0][0][1]["trt_engine_cache_path"] == "/tmp/cache"
    assert auto_fp16[0][0][1]["trt_timing_cache_path"] == "/tmp/cache"
    assert auto_fp16[0][1][0] == "CUDAExecutionProvider"
    assert auto_fp16[1][0][0] == "CUDAExecutionProvider"
    assert auto_fp16[2] == ["CPUExecutionProvider"]

    auto_fp32 = gpu_session._provider_lists("tensorrt", False, "/tmp/cache")
    assert auto_fp32[0][0][1]["trt_fp16_enable"] is False
    assert len(auto_fp32) == 3

    cuda_mode = gpu_session._provider_lists("cuda", True, "/tmp/cache")
    assert len(cuda_mode) == 2
    assert cuda_mode[0][0][0] == "CUDAExecutionProvider"
    assert cuda_mode[1] == ["CPUExecutionProvider"]

    monkeypatch.setattr(
        gpu_session.ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    cuda_only = gpu_session._provider_lists("auto", True, "/tmp/cache")
    assert len(cuda_only) == 2
    assert cuda_only[0][0][0] == "CUDAExecutionProvider"
    assert cuda_only[1] == ["CPUExecutionProvider"]


# ─── 2. gpu_session.create_session (mocked ORT providers) ──────────────────────


def test_create_session_trt_happy_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    logger = _CaptureLogger()
    created: list[tuple[str, Any, list[Any]]] = []

    monkeypatch.setattr(
        gpu_session.ort,
        "get_available_providers",
        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(gpu_session.ort, "preload_dlls", lambda: None, raising=False)

    def _fake_inf(model_path: str, sess_options=None, providers=None):
        created.append((model_path, sess_options, providers))
        return _FakeSession("TensorrtExecutionProvider", shape=["batch", "c", "h", "w"])

    monkeypatch.setattr(gpu_session.ort, "InferenceSession", _fake_inf)

    sess, active = gpu_session.create_session(
        str(tmp_path / "detection.onnx"),
        logger=logger,
        mode="auto",
        fp16=True,
        cache_dir=str(tmp_path / "trt_cache"),
        warmup=True,
    )
    assert active == "TensorrtExecutionProvider"
    assert gpu_session.short_label(active) == "GPU:TRT"
    assert len(sess.run_calls) == 3
    assert sess.run_calls[0][1]["images"].shape == (1, 3, 640, 640)
    assert (tmp_path / "trt_cache" / "detection").is_dir()
    assert created[0][2][0][1]["trt_engine_cache_path"] == str(tmp_path / "trt_cache" / "detection")
    assert any("TensorRT motoru hazırlanıyor" in m for m in logger.infos)
    assert not any("GPU KULLANILMIYOR" in w for w in logger.warns)


def test_create_session_trt_init_and_lazy_warmup_fallback_to_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        gpu_session.ort,
        "get_available_providers",
        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    # 2a) TRT fails at InferenceSession() construction -> falls back to CUDA
    logger_init = _CaptureLogger()

    def _fail_trt_init(model_path: str, sess_options=None, providers=None):
        first = providers[0] if isinstance(providers[0], str) else providers[0][0]
        if first == "TensorrtExecutionProvider":
            raise RuntimeError("libnvinfer missing")
        return _FakeSession("CUDAExecutionProvider")

    monkeypatch.setattr(gpu_session.ort, "InferenceSession", _fail_trt_init)
    sess, active = gpu_session.create_session(
        str(tmp_path / "model.onnx"),
        logger=logger_init,
        mode="auto",
        cache_dir=str(tmp_path / "cache1"),
        warmup=True,
    )
    assert active == "CUDAExecutionProvider"
    assert gpu_session.short_label(active) == "GPU:CUDA"
    assert len(sess.run_calls) == 3
    assert any("provider listesi başarısız" in w for w in logger_init.warns)
    assert not any("GPU KULLANILMIYOR" in w for w in logger_init.warns)

    # 2b) TRT constructs OK but fails lazily during warmup run() -> falls back to CUDA
    logger_lazy = _CaptureLogger()

    def _fail_trt_warmup(model_path: str, sess_options=None, providers=None):
        first = providers[0] if isinstance(providers[0], str) else providers[0][0]
        if first == "TensorrtExecutionProvider":
            return _FakeSession("TensorrtExecutionProvider", run_error=RuntimeError("TRT engine build error"))
        return _FakeSession("CUDAExecutionProvider")

    monkeypatch.setattr(gpu_session.ort, "InferenceSession", _fail_trt_warmup)
    sess2, active2 = gpu_session.create_session(
        str(tmp_path / "model.onnx"),
        logger=logger_lazy,
        mode="auto",
        cache_dir=str(tmp_path / "cache2"),
        warmup=True,
    )
    assert active2 == "CUDAExecutionProvider"
    assert gpu_session.short_label(active2) == "GPU:CUDA"
    assert len(sess2.run_calls) == 3
    assert any("provider listesi başarısız" in w for w in logger_lazy.warns)
    assert not any("GPU KULLANILMIYOR" in w for w in logger_lazy.warns)


def test_create_session_cpu_warning_and_preload_safety(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(gpu_session.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(
        gpu_session.ort,
        "InferenceSession",
        lambda model_path, sess_options=None, providers=None: _FakeSession("CPUExecutionProvider"),
    )

    monkeypatch.setattr(
        gpu_session.ort,
        "preload_dlls",
        lambda: (_ for _ in ()).throw(OSError("dll missing")),
        raising=False,
    )
    logger_auto = _CaptureLogger()
    _, active_auto = gpu_session.create_session(
        str(tmp_path / "det.onnx"),
        logger=logger_auto,
        mode="auto",
        cache_dir=str(tmp_path / "cache"),
        warmup=False,
    )
    assert active_auto == "CPUExecutionProvider"
    assert gpu_session.short_label(active_auto) == "CPU"
    assert any("GPU KULLANILMIYOR" in w for w in logger_auto.warns)

    monkeypatch.delattr(gpu_session.ort, "preload_dlls", raising=False)
    logger_cpu = _CaptureLogger()
    _, active_cpu = gpu_session.create_session(
        str(tmp_path / "det.onnx"),
        logger=logger_cpu,
        mode="cpu",
        cache_dir=str(tmp_path / "cache"),
        warmup=False,
    )
    assert active_cpu == "CPUExecutionProvider"
    assert not any("GPU KULLANILMIYOR" in w for w in logger_cpu.warns)


# ─── 3. Real ONNX smoke test ─────────────────────────────────────────────────


def test_create_session_real_onnx_models(tmp_path: Path) -> None:
    assert _DET_ONNX.is_file(), f"Missing {_DET_ONNX}"
    assert _LANE_ONNX.is_file(), f"Missing {_LANE_ONNX}"

    for model_path in (_DET_ONNX, _LANE_ONNX):
        logger = _CaptureLogger()
        sess, active = gpu_session.create_session(
            str(model_path),
            logger=logger,
            mode="auto",
            threads=2,
            cache_dir=str(tmp_path / "trt"),
            warmup=True,
        )
        assert active in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
        assert len(sess.get_inputs()) >= 1


# ─── 4. CameraPerceptionYuvNode GPU wiring, HUD & local inference ─────────────


def test_camera_perception_node_gpu_params_hud_and_real_inference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import rclpy
    import camera_perception_yuv_node as cpn

    calls: list[dict[str, Any]] = []

    def _fake_create_session(model_path, logger=None, mode="auto", fp16=True, threads=0, **kwargs):
        calls.append({"model_path": model_path, "mode": mode, "fp16": fp16, "threads": threads})
        prov = {
            "tensorrt": "TensorrtExecutionProvider",
            "cuda": "CUDAExecutionProvider",
        }.get(mode, "CPUExecutionProvider")
        return _FakeSession(prov), prov

    monkeypatch.setattr(cpn, "create_session", _fake_create_session)
    put_texts: list[str] = []
    orig_put_text = cpn.cv2.putText

    def _spy_put_text(img, text, *args, **kwargs):
        put_texts.append(text)
        return orig_put_text(img, text, *args, **kwargs)

    monkeypatch.setattr(cpn.cv2, "putText", _spy_put_text)

    try:
        for mode_arg, fp16_arg, expected_prov, expected_on_gpu, expected_badge in (
            ("tensorrt", "true", "TensorrtExecutionProvider", True, "[GPU:TRT]"),
            ("cuda", "false", "CUDAExecutionProvider", True, "[GPU:CUDA]"),
            ("cpu", "true", "CPUExecutionProvider", False, "[CPU]"),
        ):
            rclpy.try_shutdown()
            rclpy.init(
                args=[
                    "--ros-args",
                    "-p",
                    f"model_path:={_DET_ONNX}",
                    "-p",
                    f"gpu_provider:={mode_arg}",
                    "-p",
                    f"trt_fp16:={fp16_arg}",
                ]
            )
            node = cpn.CameraPerceptionYuvNode()
            try:
                assert calls[-1]["mode"] == mode_arg
                assert calls[-1]["fp16"] is (fp16_arg == "true")
                assert node._local_provider == expected_prov
                assert node._on_gpu is expected_on_gpu
                node._show_window = True
                put_texts.clear()
                assert node._run_inference(np.zeros((480, 640, 3), dtype=np.uint8)) is True
                assert any(expected_badge in t for t in put_texts), put_texts
            finally:
                node.close()
                node.destroy_node()
                rclpy.try_shutdown()

        class _DeadRemote:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def ping(self):
                raise ConnectionRefusedError("down")

            def infer_det_letterboxed(self, *args, **kwargs):
                raise ConnectionResetError("dropped")

            def close(self):
                pass

        monkeypatch.setattr(cpn, "YuvNpuClient", _DeadRemote)
        rclpy.try_shutdown()
        rclpy.init(
            args=[
                "--ros-args",
                "-p",
                f"model_path:={_DET_ONNX}",
                "-p",
                "remote_host:=127.0.0.1",
            ]
        )
        node_fb = cpn.CameraPerceptionYuvNode()
        try:
            warn_msgs: list[str] = []
            monkeypatch.setattr(node_fb.get_logger(), "warn", lambda m, **kw: warn_msgs.append(m))
            node_fb._remote_retry_after = 0.0
            node_fb._run_inference(np.zeros((480, 640, 3), dtype=np.uint8))
            assert any("yerel GPU/CPU oturumuna düşülüyor." in w for w in warn_msgs)
            src = Path(cpn.__file__).read_text(encoding="utf-8")
            assert "yerel CPU oturumuna düşülüyor." not in src
            assert "yerel GPU/CPU oturumuna düşülüyor." in src

            node_fb._remote = type(
                "_GoodRemote",
                (),
                {
                    "infer_det_letterboxed": lambda *a, **k: (
                        [],
                        [],
                        [],
                        {"mode": "yuv_compact", "provider": "CoreMLExecutionProvider"},
                    ),
                    "close": lambda self: None,
                },
            )()
            node_fb._remote_active = True
            node_fb._show_window = True
            put_texts.clear()
            assert node_fb._run_inference(np.zeros((480, 640, 3), dtype=np.uint8)) is True
            assert any("[NPU-YUV:CoreML]" in t for t in put_texts), put_texts
        finally:
            node_fb.close()
            node_fb.destroy_node()
            rclpy.try_shutdown()
    finally:
        rclpy.try_shutdown()

    # 4b) Real detection.onnx inference for BOTH bgr8 and rgb8 + C-contiguous float32 check
    monkeypatch.undo()
    try:
        rclpy.try_shutdown()
        rclpy.init(
            args=[
                "--ros-args",
                "-p",
                f"model_path:={_DET_ONNX}",
                "-p",
                "gpu_provider:=cpu",
                "-p",
                "onnx_threads:=2",
            ]
        )
        node_real = cpn.CameraPerceptionYuvNode()
        captured_inputs: list[np.ndarray] = []
        orig_run = node_real._session.run

        def _spy_run(output_names, feed):
            captured_inputs.append(next(iter(feed.values())))
            return orig_run(output_names, feed)

        node_real._session.run = _spy_run
        try:
            frame_bgr = np.full((720, 1280, 3), (80, 120, 180), dtype=np.uint8)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            assert node_real._run_inference(frame_bgr, frame_enc="bgr8") is True
            assert node_real._run_inference(frame_rgb, frame_enc="rgb8") is True
            assert len(captured_inputs) == 2
            for inp in captured_inputs:
                assert inp.shape == (1, 3, 640, 640)
                assert inp.dtype == np.float32
                assert inp.flags["C_CONTIGUOUS"] is True
            assert np.array_equal(captured_inputs[0], captured_inputs[1])
        finally:
            node_real.close()
            node_real.destroy_node()
            rclpy.try_shutdown()
    finally:
        rclpy.try_shutdown()


# ─── 5. LaneTestYuvNode GPU wiring, preprocess & async real inference ─────────


def test_lane_test_node_gpu_params_and_real_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    import rclpy
    import lane_test_yuv_node as ltn

    rng = np.random.default_rng(7)
    bgr = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pre_bgr = ltn.preprocess(bgr)
    pre_rgb = ltn.preprocess(rgb, input_encoding="rgb8")
    assert pre_bgr.shape == (1, 3, 640, 640)
    assert pre_bgr.dtype == np.float32
    assert pre_bgr.flags["C_CONTIGUOUS"] is True
    assert pre_rgb.flags["C_CONTIGUOUS"] is True
    assert np.array_equal(pre_bgr, pre_rgb)

    calls: list[dict[str, Any]] = []

    def _fake_create_session(model_path, logger=None, mode="auto", fp16=True, threads=0, **kwargs):
        calls.append({"model_path": model_path, "mode": mode, "fp16": fp16, "threads": threads})
        prov = {
            "tensorrt": "TensorrtExecutionProvider",
            "cuda": "CUDAExecutionProvider",
        }.get(mode, "CPUExecutionProvider")
        return _FakeSession(prov), prov

    monkeypatch.setattr(ltn, "create_session", _fake_create_session)
    try:
        for mode_arg, fp16_arg, expected_prov, expected_on_gpu, expected_lbl in (
            ("tensorrt", "true", "TensorrtExecutionProvider", True, "GPU:TRT"),
            ("cuda", "false", "CUDAExecutionProvider", True, "GPU:CUDA"),
            ("cpu", "true", "CPUExecutionProvider", False, "CPU"),
        ):
            rclpy.try_shutdown()
            rclpy.init(
                args=[
                    "--ros-args",
                    "-p",
                    f"model_path:={_LANE_ONNX}",
                    "-p",
                    f"gpu_provider:={mode_arg}",
                    "-p",
                    f"trt_fp16:={fp16_arg}",
                ]
            )
            node = ltn.LaneTestYuvNode()
            try:
                assert calls[-1]["mode"] == mode_arg
                assert calls[-1]["fp16"] is (fp16_arg == "true")
                assert node.active_provider == expected_prov
                assert node.on_gpu is expected_on_gpu
                assert node._backend_label() == expected_lbl
                node._remote_active = True
                node._remote_tag = "NPU-YUV:CoreML"
                assert node._backend_label() == "NPU-YUV:CoreML"
            finally:
                node.destroy_node()
                rclpy.try_shutdown()
    finally:
        rclpy.try_shutdown()

    # Real model.onnx async 3-stage pipeline inference check (using rgb8 msg)
    monkeypatch.undo()
    try:
        rclpy.try_shutdown()
        rclpy.init(
            args=[
                "--ros-args",
                "-p",
                f"model_path:={_LANE_ONNX}",
                "-p",
                "gpu_provider:=cpu",
                "-p",
                "onnx_threads:=2",
            ]
        )
        node_real = ltn.LaneTestYuvNode()
        captured_inputs: list[np.ndarray] = []
        orig_run = node_real.session.run

        def _spy_run(output_names, feed):
            captured_inputs.append(next(iter(feed.values())))
            return orig_run(output_names, feed)

        node_real.session.run = _spy_run
        try:
            road_bgr = np.full((720, 1280, 3), 75, dtype=np.uint8)
            cv2.line(road_bgr, (450, 720), (590, 400), (235, 235, 235), 14)
            cv2.line(road_bgr, (840, 720), (690, 400), (235, 235, 235), 14)
            road_rgb = cv2.cvtColor(road_bgr, cv2.COLOR_BGR2RGB)
            msg = node_real.bridge.cv2_to_imgmsg(road_rgb, "rgb8")
            node_real.image_callback(msg)

            deadline = time.monotonic() + 10.0
            while node_real._frame_count < 1 and time.monotonic() < deadline:
                time.sleep(0.05)

            assert node_real._frame_count >= 1, "Async lane pipeline did not complete frame within 10s"
            assert len(captured_inputs) == 1
            inp = captured_inputs[0]
            assert inp.shape == (1, 3, 640, 640)
            assert inp.dtype == np.float32
            assert inp.flags["C_CONTIGUOUS"] is True
        finally:
            node_real.destroy_node()
            rclpy.try_shutdown()
    finally:
        rclpy.try_shutdown()


# ─── 6. sim_deosv2.launch.py GPU arguments, env vars, and node commands ──────


def test_sim_deosv2_launch_gpu_args_env_and_node_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from launch import LaunchContext
    from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable

    fake_home = tmp_path / "home"
    sp = (
        fake_home
        / ".local"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    nv_cublas = sp / "nvidia" / "cublas" / "lib"
    trt_libs = sp / "tensorrt_libs"
    nv_cublas.mkdir(parents=True)
    trt_libs.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/existing_ld")
    monkeypatch.delenv("FASTRTPS_DEFAULT_PROFILES_FILE", raising=False)

    launch_mod = _load_launch_module()
    ld, ctx, default_cmds, default_gz = _extract_post_spawn_cmds(launch_mod)

    defaults = {
        arg.name: "".join(p.perform(ctx) for p in arg.default_value) if arg.default_value else ""
        for arg in ld.get_launch_arguments()
    }
    assert defaults["gpu_provider"] == "auto"
    assert defaults["trt_fp16"] == "true"
    assert defaults["det_every_n"] == "1"
    assert defaults["wsl_nvidia_adapter"] == "false"
    assert defaults["real_time_factor"] == "auto"

    env_actions: dict[str, SetEnvironmentVariable] = {}
    mesa_idx = None
    first_include_idx = None
    for idx, entity in enumerate(ld.entities):
        if isinstance(entity, SetEnvironmentVariable):
            name = "".join(p.perform(ctx) for p in entity.name)
            env_actions[name] = entity
            if name == "MESA_D3D12_DEFAULT_ADAPTER_NAME":
                mesa_idx = idx
        elif isinstance(entity, IncludeLaunchDescription) and first_include_idx is None:
            first_include_idx = idx

    assert mesa_idx is not None and first_include_idx is not None
    assert mesa_idx < first_include_idx

    ld_parts = "".join(p.perform(ctx) for p in env_actions["LD_LIBRARY_PATH"].value).split(":")
    assert str(nv_cublas) in ld_parts
    assert str(trt_libs) in ld_parts
    assert "/tmp/existing_ld" in ld_parts

    fastdds_val = "".join(p.perform(ctx) for p in env_actions["FASTRTPS_DEFAULT_PROFILES_FILE"].value)
    assert fastdds_val == str((_THIS_DIR / "fastdds_shm.xml").resolve())

    mesa_entity = env_actions["MESA_D3D12_DEFAULT_ADAPTER_NAME"]
    assert "".join(p.perform(ctx) for p in mesa_entity.value) == "NVIDIA"
    assert mesa_entity.condition.evaluate(ctx) is False
    ctx_nv = LaunchContext()
    ctx_nv.launch_configurations["wsl_nvidia_adapter"] = "true"
    assert mesa_entity.condition.evaluate(ctx_nv) is True

    # (a) Default command lines
    det_default = default_cmds["camera_perception_yuv_node.py"]
    lane_default = default_cmds["lane_test_yuv_node.py"]
    assert "process_every_n:=1" in det_default
    assert "min_infer_interval_s:=0.0" in det_default
    assert "gpu_provider:=auto" in det_default
    assert "trt_fp16:=true" in det_default
    assert not any(arg.startswith("remote_host:=") for arg in det_default)
    assert "gpu_provider:=auto" in lane_default
    assert "trt_fp16:=true" in lane_default
    assert not any(arg.startswith("remote_host:=") for arg in lane_default)
    assert default_gz[0][default_gz[0].index("--req") + 1] == (
        "max_step_size: 0.01 real_time_factor: 0.5 real_time_update_rate: 50"
    )

    # (b) Explicit overrides
    _, _, ov_cmds, ov_gz = _extract_post_spawn_cmds(
        launch_mod,
        {
            "gpu_provider": "cuda",
            "trt_fp16": "false",
            "det_every_n": "2",
            "real_time_factor": "1.0",
        },
    )
    assert "process_every_n:=2" in ov_cmds["camera_perception_yuv_node.py"]
    assert "gpu_provider:=cuda" in ov_cmds["camera_perception_yuv_node.py"]
    assert "trt_fp16:=false" in ov_cmds["camera_perception_yuv_node.py"]
    assert "gpu_provider:=cuda" in ov_cmds["lane_test_yuv_node.py"]
    assert "trt_fp16:=false" in ov_cmds["lane_test_yuv_node.py"]
    assert ov_gz[0][ov_gz[0].index("--req") + 1] == (
        "max_step_size: 0.01 real_time_factor: 1.0 real_time_update_rate: 100"
    )

    # (c) low_spec:=true
    _, _, ls_cmds, ls_gz = _extract_post_spawn_cmds(launch_mod, {"low_spec": "true"})
    assert "process_every_n:=2" in ls_cmds["camera_perception_yuv_node.py"]
    assert "min_infer_interval_s:=0.45" in ls_cmds["camera_perception_yuv_node.py"]
    assert ls_gz[0][ls_gz[0].index("--req") + 1] == (
        "max_step_size: 0.01 real_time_factor: 0.35 real_time_update_rate: 35"
    )

    # (d) Backward-compatible npu_host:=192.168.83.1 (keeps yuv2.3 min_infer_interval_s:=0.25)
    _, _, npu_cmds, _ = _extract_post_spawn_cmds(launch_mod, {"npu_host": "192.168.83.1"})
    assert "min_infer_interval_s:=0.25" in npu_cmds["camera_perception_yuv_node.py"]
    assert "remote_host:=192.168.83.1" in npu_cmds["camera_perception_yuv_node.py"]
    assert "remote_host:=192.168.83.1" in npu_cmds["lane_test_yuv_node.py"]


# ─── 7. mac_npu_yuv_server CoreML compute units mapping & logging ────────────


def test_mac_npu_server_coreml_mapping_and_failure_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        mac_npu_yuv_server.ort,
        "get_available_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )

    for cli_val, expected_ml in (
        ("CPU_AND_GPU", "CPUAndGPU"),
        ("CPU_AND_NE", "CPUAndNeuralEngine"),
        ("CPU_ONLY", "CPUOnly"),
    ):
        cands = mac_npu_yuv_server._build_provider_candidates(
            "coreml", cli_val, str(tmp_path / "coreml_cache")
        )
        assert len(cands) == 3
        assert cands[0][0][1]["MLComputeUnits"] == expected_ml
        assert cands[1][0][1]["MLComputeUnits"] == expected_ml
        assert ["CoreMLExecutionProvider", "CPUExecutionProvider"] not in cands
        assert cands[2] == ["CPUExecutionProvider"]

    cands_all = mac_npu_yuv_server._build_provider_candidates(
        "coreml", "ALL", str(tmp_path / "coreml_cache")
    )
    assert len(cands_all) == 4
    assert cands_all[2] == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert cands_all[3] == ["CPUExecutionProvider"]

    def _fail_first(model_path, sess_options=None, providers=None):
        if isinstance(providers[0], tuple) and "ModelFormat" in providers[0][1]:
            raise RuntimeError("MLProgram unsupported")
        return _FakeSession("CoreMLExecutionProvider")

    monkeypatch.setattr(mac_npu_yuv_server.ort, "InferenceSession", _fail_first)
    sess = mac_npu_yuv_server._load_session(
        "dummy.onnx", "coreml", "CPU_AND_GPU", str(tmp_path / "coreml_cache")
    )
    assert sess.get_providers() == ["CoreMLExecutionProvider"]
    err = capsys.readouterr().err
    assert "provider candidate failed" in err
