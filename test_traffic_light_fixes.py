#!/usr/bin/env python3
"""Regression tests for yuv_dene2 traffic light logic, pole distance gating, and state publishing."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
elif sys.path[0] != str(_THIS_DIR):
    sys.path.remove(str(_THIS_DIR))
    sys.path.insert(0, str(_THIS_DIR))

import perception_pipeline_node as ppn  # noqa: E402
from traffic_light_logic import (  # noqa: E402
    CONFIRM_FRAMES as LIGHT_CONFIRM_FRAMES,
    LIGHT_VALIDITY_SECONDS,
    YELLOW_SPEED_RATIO,
    LightColor,
    LightDetection,
    TrafficLightLogic,
)
from traffic_sign_logic import (  # noqa: E402
    CONFIRM_FRAMES as SIGN_CONFIRM_FRAMES,
    SignClass,
    SignDetection,
    TrafficSignLogic,
)


class _FakePub:
    def __init__(self) -> None:
        self.messages: list[object] = []

    def publish(self, msg) -> None:
        self.messages.append(msg)


def _make_pipeline_node(now: float = 100.0) -> tuple[ppn.PerceptionPipelineNode, list[float]]:
    node = object.__new__(ppn.PerceptionPipelineNode)
    now_ref = [float(now)]
    node._clock = None
    node._now_s = lambda: now_ref[0]

    node._traffic_light_logic = TrafficLightLogic()
    node._traffic_sign_logic = TrafficSignLogic()
    node._decision_arbiter = ppn.DecisionArbiter()

    node._last_light_state = None
    node._last_sign_state = None
    node._last_obstacle_state = None
    node._last_park_state = None
    node._park_mode = False

    node._last_detection_time = None
    node._lidar_stamp = -float("inf")
    node.LIDAR_TIMEOUT_S = 1.0
    node._poles = []
    node._poles_stamp = -float("inf")
    node._detection_count = 0

    node._pub_light = _FakePub()
    node._pub_sign = _FakePub()
    node._pub_obstacle = _FakePub()
    node._pub_turn_permissions = _FakePub()
    node._pub_decision_debug = _FakePub()
    node._pub_park_complete = _FakePub()
    return node, now_ref


def _feed_light(
    logic: TrafficLightLogic,
    detections: list[LightDetection],
    *,
    frames: int = LIGHT_CONFIRM_FRAMES,
    t0: float = 10.0,
    dt: float = 0.1,
    vehicle_speed_mps: float | None = None,
):
    state = None
    for i in range(frames):
        state = logic.update(detections, now=t0 + i * dt, vehicle_speed_mps=vehicle_speed_mps)
    return state


def test_import_priority_loads_yuv_dene2_traffic_light_logic() -> None:
    """Importing perception_pipeline_node from yuv_dene2 must load yuv_dene2/traffic_light_logic.py
    and alias deos_algorithms.traffic_light_logic to it, even if araba/lib/araba is on sys.path."""
    araba_lib_candidates = (
        _THIS_DIR / "ros2_ws" / "install" / "araba" / "lib" / "araba",
        _THIS_DIR.parent
        / "Entegrasyon"
        / "simulation_architecture-1_yuv23"
        / "simulation_architecture-main-arch"
        / "install"
        / "araba"
        / "lib"
        / "araba",
        _THIS_DIR.parent
        / "Entegrasyon"
        / "simulation_architecture-1"
        / "simulation_architecture-main-arch"
        / "install"
        / "araba"
        / "lib"
        / "araba",
        _THIS_DIR / "ros2_ws" / "src" / "araba" / "scripts",
    )
    araba_lib = next((p for p in araba_lib_candidates if (p / "traffic_light_logic.py").exists()), None)
    assert araba_lib is not None, f"Expected reference file in one of {araba_lib_candidates}"

    script = f"""
import importlib.util
import sys
from pathlib import Path

araba_lib = {str(araba_lib)!r}
yuv_dir = {str(_THIS_DIR)!r}

# Put stale araba_lib at sys.path[0] beforehand to simulate worst-case PYTHONPATH ordering
sys.path.insert(0, araba_lib)
sys.path.append(yuv_dir)

expected_ppn = (Path(yuv_dir) / "perception_pipeline_node.py").resolve()
spec = importlib.util.spec_from_file_location("perception_pipeline_node", expected_ppn)
perception_pipeline_node = importlib.util.module_from_spec(spec)
sys.modules["perception_pipeline_node"] = perception_pipeline_node
spec.loader.exec_module(perception_pipeline_node)
import traffic_light_logic
import deos_algorithms.traffic_light_logic as dtll

expected_tll = (Path(yuv_dir) / "traffic_light_logic.py").resolve()

assert Path(perception_pipeline_node.__file__).resolve() == expected_ppn, perception_pipeline_node.__file__
assert Path(traffic_light_logic.__file__).resolve() == expected_tll, traffic_light_logic.__file__
assert Path(dtll.__file__).resolve() == expected_tll, dtll.__file__
assert sys.modules["deos_algorithms.traffic_light_logic"] is sys.modules["traffic_light_logic"]
assert perception_pipeline_node.TrafficLightLogic is traffic_light_logic.TrafficLightLogic
assert "araba/lib/araba" not in str(Path(traffic_light_logic.__file__).resolve())
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess import check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_distance_tracks_current_frame_not_monotonic_min() -> None:
    """last_distance_m must track the current frame rather than monotonically latching an old minimum."""
    logic = TrafficLightLogic()
    st_close = _feed_light(
        logic,
        [LightDetection(LightColor.GREEN, 0.90, (600.0, 200.0, 680.0, 348.0), estimated_distance_m=4.4)],
        t0=10.0,
    )
    assert st_close.active_color == LightColor.GREEN
    assert st_close.last_distance_m == pytest.approx(4.4)

    st_far = logic.update(
        [LightDetection(LightColor.GREEN, 0.90, (620.0, 200.0, 650.0, 232.0), estimated_distance_m=20.0)],
        now=10.2,
    )
    assert st_far.active_color == LightColor.GREEN
    assert st_far.last_distance_m == pytest.approx(20.0)

    # A 1-frame 4.0 m spike on RED followed by 20.0 m must NOT trigger RED_LATCH
    logic_spike = TrafficLightLogic()
    st1 = logic_spike.update(
        [LightDetection(LightColor.RED, 0.90, (600.0, 200.0, 690.0, 360.0), estimated_distance_m=4.0)],
        now=20.0,
    )
    assert st1.red_latch_active is False
    assert st1.must_stop is False

    st2 = logic_spike.update(
        [LightDetection(LightColor.RED, 0.90, (620.0, 200.0, 650.0, 232.0), estimated_distance_m=20.0)],
        now=20.1,
    )
    assert st2.active_color == LightColor.RED
    assert st2.last_distance_m == pytest.approx(20.0)
    assert st2.must_stop is False
    assert st2.red_latch_active is False
    assert st2.speed_cap_ratio == pytest.approx(1.0)


def test_duplicate_detections_in_single_frame_do_not_bypass_confirm_frames() -> None:
    """Multiple boxes of the same class in 1 frame must only count as 1 frame toward CONFIRM_FRAMES."""
    assert LIGHT_CONFIRM_FRAMES >= 2
    light_logic = TrafficLightLogic()
    dup_reds = [
        LightDetection(LightColor.RED, 0.92, (600.0, 200.0, 660.0, 310.0), estimated_distance_m=5.0),
        LightDetection(LightColor.RED, 0.85, (610.0, 205.0, 665.0, 310.0), estimated_distance_m=5.5),
    ]
    st_light_1 = light_logic.update(dup_reds, now=10.0)
    assert st_light_1.active_color is None
    assert st_light_1.must_stop is False
    assert st_light_1.red_latch_active is False

    # Confirm on frame 2
    st_light_2 = light_logic.update([dup_reds[0]], now=10.1)
    assert st_light_2.active_color == LightColor.RED
    assert st_light_2.must_stop is True
    assert st_light_2.red_latch_active is True

    assert SIGN_CONFIRM_FRAMES >= 3
    sign_logic = TrafficSignLogic()
    dup_signs = [
        SignDetection(SignClass.NO_ENTRY, 0.93, (500.0, 200.0, 560.0, 260.0), estimated_distance_m=4.5),
        SignDetection(SignClass.NO_ENTRY, 0.88, (505.0, 202.0, 565.0, 262.0), estimated_distance_m=4.8),
        SignDetection(SignClass.NO_ENTRY, 0.84, (510.0, 204.0, 570.0, 264.0), estimated_distance_m=5.0),
    ]
    st_sign_1 = sign_logic.update(dup_signs, now=10.0)
    assert st_sign_1.active_signs == []
    assert st_sign_1.entry_blocked is False
    assert st_sign_1.must_stop_soon is False

    st_sign_2 = sign_logic.update([dup_signs[0]], now=10.1)
    assert st_sign_2.active_signs == []
    assert st_sign_2.entry_blocked is False

    st_sign_3 = sign_logic.update([dup_signs[0]], now=10.2)
    assert SignClass.NO_ENTRY in st_sign_3.active_signs
    assert st_sign_3.entry_blocked is True


def test_far_green_does_not_open_red_latch_or_override_close_red() -> None:
    """A far >15 m green light must neither unlock an active red latch nor override a close red."""
    # 1) Stopped on 5 m RED -> 25 m GREEN keeps latch active -> 6 m GREEN releases latch
    logic = TrafficLightLogic()
    st_red = _feed_light(
        logic,
        [LightDetection(LightColor.RED, 0.92, (610.0, 200.0, 670.0, 330.0), estimated_distance_m=5.0)],
        t0=10.0,
    )
    assert st_red.active_color == LightColor.RED
    assert st_red.must_stop is True
    assert st_red.red_latch_active is True

    # Past LIGHT_VALIDITY_SECONDS so only the far 25 m GREEN is active
    st_far_green = _feed_light(
        logic,
        [LightDetection(LightColor.GREEN, 0.90, (625.0, 200.0, 655.0, 226.0), estimated_distance_m=25.0)],
        t0=12.0,
    )
    assert st_far_green.red_latch_active is True
    assert st_far_green.must_stop is True
    assert st_far_green.can_go is False
    assert st_far_green.speed_cap_ratio == pytest.approx(0.0)

    # Close 6 m GREEN releases the red latch
    st_close_green = _feed_light(
        logic,
        [LightDetection(LightColor.GREEN, 0.90, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        t0=12.3,
    )
    assert st_close_green.active_color == LightColor.GREEN
    assert st_close_green.red_latch_active is False
    assert st_close_green.must_stop is False
    assert st_close_green.can_go is True
    assert st_close_green.speed_cap_ratio == pytest.approx(1.0)

    # 2) Close 5 m RED + newer 25 m GREEN in memory -> RED still wins in _decide()
    logic_both = TrafficLightLogic()
    _feed_light(
        logic_both,
        [LightDetection(LightColor.RED, 0.92, (610.0, 200.0, 670.0, 330.0), estimated_distance_m=5.0)],
        t0=30.0,
    )
    st_override_check = _feed_light(
        logic_both,
        [LightDetection(LightColor.GREEN, 0.92, (625.0, 200.0, 655.0, 226.0), estimated_distance_m=25.0)],
        t0=30.2,
    )
    assert st_override_check.active_color == LightColor.RED
    assert st_override_check.must_stop is True
    assert st_override_check.can_go is False
    assert st_override_check.red_latch_active is True


def test_stale_green_speed_cap_published_when_active_color_none() -> None:
    """PerceptionPipelineNode._publish_states() must publish speed_cap:0.50 during _apply_stale_green
    even when active_color is None."""
    node, now_ref = _make_pipeline_node(now=10.0)

    # Confirm GREEN, then let memory expire into the stale-green window
    _feed_light(
        node._traffic_light_logic,
        [LightDetection(LightColor.GREEN, 0.90, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        t0=10.0,
        dt=0.1,
    )
    now_ref[0] = 10.1 + LIGHT_VALIDITY_SECONDS + 0.4  # 12.0s: expired, inside 6s stale window
    stale_state = node._traffic_light_logic.update([], now=now_ref[0])
    assert stale_state.active_color is None
    assert stale_state.must_stop is False
    assert stale_state.speed_cap_ratio == pytest.approx(0.5)

    node._last_light_state = stale_state
    node._publish_states()

    light_payload = node._pub_light.messages[-1].data
    assert "color:none|" in light_payload
    assert "speed_cap:0.50|" in light_payload
    assert "must_stop:False|" in light_payload
    assert "can_go:False|" in light_payload

    debug_payload = json.loads(node._pub_decision_debug.messages[-1].data)
    assert debug_payload["final"]["speed_cap"] == pytest.approx(0.5)

    # When _last_light_state is None, fallback string is still published
    node._last_light_state = None
    node._publish_states()
    assert node._pub_light.messages[-1].data == "color:none|must_stop:False|can_go:True|reason:no_detections"


def test_pole_distance_rejects_foreground_sign_pole_mismatch_for_lights() -> None:
    """check_light_bbox=True must reject a foreground sign pole whose distance disagrees with
    the traffic light bbox height, while matching a consistent pole."""
    node, _ = _make_pipeline_node(now=100.0)
    node._poles_stamp = 100.0

    # 18 m light (h=36px -> d_bbox ~18.09 m) + 4.5 m foreground pole on same ray (u=640)
    node._poles = [{"distance_m": 4.5, "lateral_m": 0.0}]
    far_light = LightDetection(
        color=LightColor.RED,
        confidence=0.90,
        bbox_px=(620.0, 200.0, 660.0, 236.0),  # u=640, h=36
        estimated_distance_m=None,
    )
    node._assign_distances_from_poles([far_light], check_light_bbox=True)
    assert far_light.estimated_distance_m is None

    # If a valid ~18 m pole is also present on the same ray, the 4.5 m pole is skipped and 18.0 m matches
    node._poles = [
        {"distance_m": 4.5, "lateral_m": 0.0},
        {"distance_m": 18.0, "lateral_m": 0.0},
    ]
    node._assign_distances_from_poles([far_light], check_light_bbox=True)
    assert far_light.estimated_distance_m == pytest.approx(18.0)

    # 10 m light (h=60px -> d_bbox ~10.86 m) + 10 m pole on same u -> matched
    node._poles = [{"distance_m": 10.0, "lateral_m": 0.0}]
    mid_light = LightDetection(
        color=LightColor.RED,
        confidence=0.90,
        bbox_px=(615.0, 200.0, 665.0, 260.0),  # u=640, h=60
        estimated_distance_m=None,
    )
    node._assign_distances_from_poles([mid_light], check_light_bbox=True)
    assert mid_light.estimated_distance_m == pytest.approx(10.0)


def test_red_commit_band_latch_and_green_release() -> None:
    """RED distance progression: 12 m soft slow -> 7 m hard slow -> 6 m commit+latch ->
    empty frames keep latch -> close green releases latch."""
    logic = TrafficLightLogic()

    st_12m = _feed_light(
        logic,
        [LightDetection(LightColor.RED, 0.90, (615.0, 200.0, 665.0, 254.0), estimated_distance_m=12.0)],
        t0=10.0,
    )
    assert st_12m.active_color == LightColor.RED
    assert st_12m.must_stop is False
    assert st_12m.red_latch_active is False
    assert st_12m.speed_cap_ratio == pytest.approx(0.8)

    st_7m = logic.update(
        [LightDetection(LightColor.RED, 0.90, (610.0, 200.0, 670.0, 293.0), estimated_distance_m=7.0)],
        now=10.2,
    )
    assert st_7m.active_color == LightColor.RED
    assert st_7m.must_stop is False
    assert st_7m.red_latch_active is False
    assert st_7m.speed_cap_ratio == pytest.approx(0.5)

    st_6m = logic.update(
        [LightDetection(LightColor.RED, 0.92, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        now=10.3,
    )
    assert st_6m.active_color == LightColor.RED
    assert st_6m.must_stop is True
    assert st_6m.red_latch_active is True
    assert st_6m.speed_cap_ratio == pytest.approx(0.0)

    # Empty frames past LIGHT_VALIDITY_SECONDS must retain the RED latch
    for t_empty in (12.5, 13.0):
        st_empty = logic.update([], now=t_empty)
        assert st_empty.active_color == LightColor.RED
        assert st_empty.must_stop is True
        assert st_empty.can_go is False
        assert st_empty.red_latch_active is True
        assert st_empty.speed_cap_ratio == pytest.approx(0.0)

    # Close green releases latch
    st_green = _feed_light(
        logic,
        [LightDetection(LightColor.GREEN, 0.90, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        t0=13.5,
    )
    assert st_green.active_color == LightColor.GREEN
    assert st_green.can_go is True
    assert st_green.must_stop is False
    assert st_green.red_latch_active is False
    assert st_green.speed_cap_ratio == pytest.approx(1.0)


def test_red_yellow_green_full_cycle() -> None:
    """Full traffic light cycle: G -> Y slow -> R commit+latch -> RY stays latched -> G releases immediately."""
    logic = TrafficLightLogic()

    # 1) GREEN
    st_g1 = _feed_light(
        logic,
        [LightDetection(LightColor.GREEN, 0.90, (610.0, 200.0, 670.0, 281.0), estimated_distance_m=8.0)],
        t0=10.0,
        vehicle_speed_mps=3.0,
    )
    assert st_g1.active_color == LightColor.GREEN
    assert st_g1.can_go is True
    assert st_g1.must_stop is False
    assert st_g1.red_latch_active is False

    # 2) YELLOW -> slow down
    st_y = _feed_light(
        logic,
        [LightDetection(LightColor.YELLOW, 0.90, (610.0, 200.0, 670.0, 286.0), estimated_distance_m=7.5)],
        t0=10.5,
        vehicle_speed_mps=3.0,
    )
    assert st_y.active_color == LightColor.YELLOW
    assert st_y.prepare_to_stop is True
    assert st_y.must_stop is False
    assert st_y.can_go is False
    assert st_y.red_latch_active is False
    assert st_y.speed_cap_ratio == pytest.approx(YELLOW_SPEED_RATIO)

    # 3) RED -> commit + latch
    st_r = _feed_light(
        logic,
        [LightDetection(LightColor.RED, 0.92, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        t0=11.0,
        vehicle_speed_mps=1.5,
    )
    assert st_r.active_color == LightColor.RED
    assert st_r.must_stop is True
    assert st_r.can_go is False
    assert st_r.red_latch_active is True
    assert st_r.speed_cap_ratio == pytest.approx(0.0)

    # 4) RED_YELLOW -> stays latched
    st_ry = _feed_light(
        logic,
        [
            LightDetection(LightColor.RED, 0.88, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0),
            LightDetection(LightColor.YELLOW, 0.88, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0),
        ],
        t0=12.0,
        vehicle_speed_mps=0.0,
    )
    assert st_ry.must_stop is True
    assert st_ry.can_go is False
    assert st_ry.prepare_to_move is False
    assert st_ry.red_latch_active is True
    assert st_ry.speed_cap_ratio == pytest.approx(0.0)

    # 5) GREEN (while RED/YELLOW are still inside LIGHT_VALIDITY_SECONDS) -> releases immediately on confirm
    st_g_frame1 = logic.update(
        [LightDetection(LightColor.GREEN, 0.92, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        now=12.5,
        vehicle_speed_mps=0.0,
    )
    assert st_g_frame1.red_latch_active is True
    assert st_g_frame1.must_stop is True

    st_g_release = logic.update(
        [LightDetection(LightColor.GREEN, 0.92, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        now=12.6,
        vehicle_speed_mps=0.0,
    )
    assert st_g_release.active_color == LightColor.GREEN
    assert st_g_release.can_go is True
    assert st_g_release.must_stop is False
    assert st_g_release.red_latch_active is False
    assert st_g_release.speed_cap_ratio == pytest.approx(1.0)


def test_sim_deosv2_launch_and_ogre_traffic_light_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """sim_deosv2.launch.py must auto-select traffic light models by render_engine:
    ogre2 uses the original araba model (libTrafficLightPlugin.so), while ogre
    prepends sim_deosv2/models (libTrafficLightPluginYuv2.so + glowing visuals)."""
    from launch import LaunchContext
    from launch.actions import SetEnvironmentVariable

    monkeypatch.setenv("GZ_SIM_RESOURCE_PATH", "/tmp/existing_gz_res")
    monkeypatch.setenv("GZ_SIM_SYSTEM_PLUGIN_PATH", "/tmp/existing_gz_plugins")

    launch_path = _THIS_DIR / "sim_deosv2.launch.py"
    spec = importlib.util.spec_from_file_location("sim_deosv2_launch_under_test", launch_path)
    assert spec is not None and spec.loader is not None
    launch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch_mod)

    ld = launch_mod.generate_launch_description()
    expected_models = str((_THIS_DIR / "models").resolve())
    expected_plugins = str((_THIS_DIR / "plugins").resolve())

    def _eval_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
        ctx = LaunchContext()
        for arg in ld.get_launch_arguments():
            ctx.launch_configurations[arg.name] = (
                "".join(p.perform(ctx) for p in arg.default_value) if arg.default_value else ""
            )
        if overrides:
            ctx.launch_configurations.update(overrides)
        env_map: dict[str, str] = {}
        for entity in ld.entities:
            if isinstance(entity, SetEnvironmentVariable):
                name = "".join(part.perform(ctx) for part in entity.name)
                value = "".join(part.perform(ctx) for part in entity.value)
                env_map[name] = value
        return env_map

    # 1) Default (render_engine=ogre2) -> original araba traffic_light model
    env_ogre2 = _eval_env()
    res_parts_ogre2 = env_ogre2["GZ_SIM_RESOURCE_PATH"].split(":")
    assert expected_models not in res_parts_ogre2
    assert "/tmp/existing_gz_res" in res_parts_ogre2

    plugin_parts_ogre2 = env_ogre2["GZ_SIM_SYSTEM_PLUGIN_PATH"].split(":")
    assert plugin_parts_ogre2[0] == expected_plugins
    assert "/tmp/existing_gz_plugins" in plugin_parts_ogre2

    orig_plugin_so = _THIS_DIR / "plugins" / "libTrafficLightPlugin.so"
    if orig_plugin_so.is_file():
        assert orig_plugin_so.stat().st_size > 0
        with orig_plugin_so.open("rb") as f:
            assert f.read(4) == b"\x7fELF"
    else:
        assert (_THIS_DIR / "ros2_ws" / "src" / "araba" / "models" / "traffic_light" / "CMakeLists.txt").is_file()

    # 2) Fallback (render_engine=ogre) -> isolated sim_deosv2 Pose-based override
    env_ogre = _eval_env({"render_engine": "ogre"})
    res_parts_ogre = env_ogre["GZ_SIM_RESOURCE_PATH"].split(":")
    assert res_parts_ogre[0] == expected_models
    assert "/tmp/existing_gz_res" in res_parts_ogre[1:]

    sdf_path = _THIS_DIR / "models" / "traffic_light" / "model.sdf"
    assert sdf_path.is_file()
    root = ET.parse(sdf_path).getroot()
    plugin_files = [elem.attrib.get("filename") for elem in root.findall(".//plugin")]
    assert "libTrafficLightPluginYuv2.so" in plugin_files

    visuals = {
        elem.attrib["name"]: elem
        for elem in root.findall(".//visual")
        if "name" in elem.attrib
    }
    for lamp_name in ("red_on", "yellow_on", "green_on"):
        assert lamp_name in visuals
        assert visuals[lamp_name].find("./material/emissive") is not None

    plugin_so = _THIS_DIR / "plugins" / "libTrafficLightPluginYuv2.so"
    if plugin_so.is_file():
        assert plugin_so.stat().st_size > 0
        with plugin_so.open("rb") as f:
            assert f.read(4) == b"\x7fELF"
    else:
        assert (_THIS_DIR / "models" / "traffic_light" / "CMakeLists.txt").is_file()
        assert (_THIS_DIR / "models" / "traffic_light" / "TrafficLightPluginYuv2.cc").is_file()


def test_sim_deosv2_launch_set_physics_full_speed_and_low_spec() -> None:
    """sim_deosv2.launch.py must apply RTF 0.5 / 50 Hz when low_spec=false,
    RTF 0.35 / 35 Hz when low_spec=true, and process_every_n=1 when npu_host is set."""
    from launch import LaunchContext
    from launch.actions import ExecuteProcess, OpaqueFunction, RegisterEventHandler

    launch_path = _THIS_DIR / "sim_deosv2.launch.py"
    spec = importlib.util.spec_from_file_location("sim_deosv2_launch_physics_test", launch_path)
    assert spec is not None and spec.loader is not None
    launch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch_mod)

    def _active_post_spawn_cmds(
        overrides: dict[str, str] | None = None,
    ) -> tuple[list[list[str]], dict[str, list[str]]]:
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

        gz_cmds: list[list[str]] = []
        py_cmds: dict[str, list[str]] = {}
        for act in post_actions:
            if type(act) is ExecuteProcess and (act.condition is None or act.condition.evaluate(ctx)):
                rendered = ["".join(p.perform(ctx) for p in part) for part in act.cmd]
                if rendered[:2] == ["gz", "service"]:
                    gz_cmds.append(rendered)
                elif len(rendered) >= 2 and rendered[0] == "python3":
                    py_cmds[Path(rendered[1]).name] = rendered
        return gz_cmds, py_cmds

    half_speed_req = "max_step_size: 0.01 real_time_factor: 0.5 real_time_update_rate: 50"
    low_spec_req = "max_step_size: 0.01 real_time_factor: 0.35 real_time_update_rate: 35"

    # 1) Default (low_spec:=false, world:=benim_dunyam.sdf, npu_host:="")
    default_gz, default_py = _active_post_spawn_cmds()
    assert len(default_gz) == 1
    assert "/world/benim_dunyam/set_physics" in default_gz[0]
    req_idx = default_gz[0].index("--req")
    assert default_gz[0][req_idx + 1] == half_speed_req
    assert "process_every_n:=1" in default_py["camera_perception_yuv_node.py"]
    assert "min_infer_interval_s:=0.0" in default_py["camera_perception_yuv_node.py"]

    # 2) saha_dunyasi.sdf with low_spec:=false and npu_host:=192.168.83.1
    saha_gz, saha_py = _active_post_spawn_cmds(
        {"world": "saha_dunyasi.sdf", "low_spec": "false", "npu_host": "192.168.83.1"}
    )
    assert len(saha_gz) == 1
    assert "/world/saha_dunyasi/set_physics" in saha_gz[0]
    saha_req_idx = saha_gz[0].index("--req")
    assert saha_gz[0][saha_req_idx + 1] == half_speed_req
    assert "process_every_n:=1" in saha_py["camera_perception_yuv_node.py"]
    assert "min_infer_interval_s:=0.25" in saha_py["camera_perception_yuv_node.py"]

    # 3) low_spec:=true (default world)
    low_gz, low_py = _active_post_spawn_cmds({"low_spec": "true"})
    assert len(low_gz) == 1
    assert "/world/benim_dunyam/set_physics" in low_gz[0]
    low_req_idx = low_gz[0].index("--req")
    assert low_gz[0][low_req_idx + 1] == low_spec_req
    assert "process_every_n:=2" in low_py["camera_perception_yuv_node.py"]

    # 4) Explicit real_time_factor:=1.0 override
    rtf1_gz, _ = _active_post_spawn_cmds({"real_time_factor": "1.0"})
    assert len(rtf1_gz) == 1
    rtf1_req_idx = rtf1_gz[0].index("--req")
    assert rtf1_gz[0][rtf1_req_idx + 1] == "max_step_size: 0.01 real_time_factor: 1.0 real_time_update_rate: 100"


def test_sim_deosv2_launch_gui_config_headless_and_windowed() -> None:
    """sim_deosv2.launch.py must pass --gui-config when headless=false and omit it when headless=true."""
    from launch import LaunchContext
    from launch.actions import IncludeLaunchDescription

    launch_path = _THIS_DIR / "sim_deosv2.launch.py"
    spec = importlib.util.spec_from_file_location("sim_deosv2_launch_gui_cfg_test", launch_path)
    assert spec is not None and spec.loader is not None
    launch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch_mod)

    def _render_gz_args(overrides: dict[str, str] | None = None) -> str:
        ld = launch_mod.generate_launch_description()
        ctx = LaunchContext()
        for arg in ld.get_launch_arguments():
            ctx.launch_configurations[arg.name] = (
                "".join(p.perform(ctx) for p in arg.default_value) if arg.default_value else ""
            )
        if overrides:
            ctx.launch_configurations.update(overrides)
        inc = next(e for e in ld.entities if isinstance(e, IncludeLaunchDescription))
        gz_arg_parts = dict(inc.launch_arguments)["gz_args"]
        return "".join(p if isinstance(p, str) else p.perform(ctx) for p in gz_arg_parts)

    expected_cfg = str((_THIS_DIR / "gz_gui_light.config").resolve())
    args_win = _render_gz_args({"headless": "false"})
    assert f"--gui-config {expected_cfg} " in args_win
    assert "-s " not in args_win

    args_hl = _render_gz_args({"headless": "true"})
    assert "-s " in args_hl
    assert "--gui-config" not in args_hl

    args_empty = _render_gz_args({"headless": "false", "gui_config": ""})
    assert "--gui-config" not in args_empty

    cfg_path = Path(expected_cfg)
    assert cfg_path.is_file()
    wrapped = ET.fromstring(f"<root>{cfg_path.read_text(encoding='utf-8').replace('<?xml version=\"1.0\"?>', '')}</root>")
    win = wrapped.find("./window")
    assert win is not None
    assert win.findtext("width") == "640"
    assert win.findtext("height") == "480"
    plugins = {p.attrib.get("filename"): p for p in wrapped.findall("./plugin")}
    assert set(plugins) == {
        "MinimalScene",
        "GzSceneManager",
        "InteractiveViewControl",
        "CameraTracking",
        "WorldControl",
        "WorldStats",
    }
    assert plugins["MinimalScene"].findtext("engine") == "ogre2"


def test_red_yellow_same_frame_and_far_yellow_do_not_suppress_close_red() -> None:
    """Simultaneous RED+YELLOW or a newer far (>15 m) YELLOW must never suppress a close RED,
    whereas sequential close YELLOW after unlatched RED transitions to prepare_to_move."""
    # 1) Same-frame close RED (5.5 m) + far YELLOW (25.0 m) -> RED wins + latch
    logic1 = TrafficLightLogic()
    st1 = _feed_light(
        logic1,
        [
            LightDetection(LightColor.RED, 0.92, (610.0, 200.0, 670.0, 318.0), estimated_distance_m=5.5),
            LightDetection(LightColor.YELLOW, 0.90, (625.0, 200.0, 655.0, 226.0), estimated_distance_m=25.0),
        ],
        t0=10.0,
    )
    assert st1.active_color == LightColor.RED
    assert st1.must_stop is True
    assert st1.red_latch_active is True
    assert st1.speed_cap_ratio == pytest.approx(0.0)

    # 2) Close RED (5.5 m) followed by strictly newer far YELLOW (25.0 m) -> RED still wins
    logic2 = TrafficLightLogic()
    _feed_light(
        logic2,
        [LightDetection(LightColor.RED, 0.92, (610.0, 200.0, 670.0, 318.0), estimated_distance_m=5.5)],
        t0=20.0,
    )
    st2 = _feed_light(
        logic2,
        [LightDetection(LightColor.YELLOW, 0.92, (625.0, 200.0, 655.0, 226.0), estimated_distance_m=25.0)],
        t0=20.2,
    )
    assert st2.active_color == LightColor.RED
    assert st2.must_stop is True
    assert st2.red_latch_active is True
    assert st2.speed_cap_ratio == pytest.approx(0.0)

    # 3) Moving vehicle approaching simultaneous RED_YELLOW at 6.0 m (unlatched) -> RED wins
    logic3 = TrafficLightLogic()
    st3 = _feed_light(
        logic3,
        [
            LightDetection(LightColor.RED, 0.90, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0),
            LightDetection(LightColor.YELLOW, 0.90, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0),
        ],
        t0=30.0,
        vehicle_speed_mps=2.5,
    )
    assert st3.active_color == LightColor.RED
    assert st3.must_stop is True
    assert st3.red_latch_active is True
    assert st3.speed_cap_ratio == pytest.approx(0.0)

    # 4) Sequential RED (10.0 m, unlatched) followed by strictly newer close YELLOW (7.0 m) -> YELLOW
    logic4 = TrafficLightLogic()
    st4_r = _feed_light(
        logic4,
        [LightDetection(LightColor.RED, 0.90, (610.0, 200.0, 670.0, 265.0), estimated_distance_m=10.0)],
        t0=40.0,
        vehicle_speed_mps=2.0,
    )
    assert st4_r.must_stop is False
    st4_y = _feed_light(
        logic4,
        [LightDetection(LightColor.YELLOW, 0.90, (610.0, 200.0, 670.0, 293.0), estimated_distance_m=7.0)],
        t0=40.2,
        vehicle_speed_mps=2.0,
    )
    assert st4_y.active_color == LightColor.YELLOW
    assert st4_y.prepare_to_move is True
    assert st4_y.must_stop is False


def test_far_green_and_red_clear_stale_green() -> None:
    """Far (>15 m) GREEN must not trigger stale-green slowdown after expiring, and a subsequent
    confirmed RED must clear any stale-green window."""
    # 1) Far 25 m GREEN expires -> no stale-green speed cap
    logic = TrafficLightLogic()
    _feed_light(
        logic,
        [LightDetection(LightColor.GREEN, 0.90, (625.0, 200.0, 655.0, 226.0), estimated_distance_m=25.0)],
        t0=10.0,
        dt=0.1,
    )
    st_after_far = logic.update([], now=10.1 + LIGHT_VALIDITY_SECONDS + 0.4)
    assert st_after_far.active_color is None
    assert st_after_far.speed_cap_ratio == pytest.approx(1.0)

    # 2) Close GREEN (6 m) -> brief RED (10 m, unlatched) while GREEN still active -> both expire -> no stale cap
    logic2 = TrafficLightLogic()
    _feed_light(
        logic2,
        [LightDetection(LightColor.GREEN, 0.90, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        t0=20.0,
        dt=0.1,
    )
    _feed_light(
        logic2,
        [LightDetection(LightColor.RED, 0.90, (610.0, 200.0, 670.0, 265.0), estimated_distance_m=10.0)],
        t0=20.3,
        dt=0.1,
    )
    st_after_red = logic2.update([], now=20.4 + LIGHT_VALIDITY_SECONDS + 0.4)
    assert st_after_red.active_color is None
    assert st_after_red.speed_cap_ratio == pytest.approx(1.0)

    # 3) Close GREEN expires into stale window -> RED (10 m, unlatched) confirms -> RED expires -> no stale cap
    logic3 = TrafficLightLogic()
    _feed_light(
        logic3,
        [LightDetection(LightColor.GREEN, 0.90, (610.0, 200.0, 670.0, 308.0), estimated_distance_m=6.0)],
        t0=30.0,
        dt=0.1,
    )
    st_stale = logic3.update([], now=30.1 + LIGHT_VALIDITY_SECONDS + 0.2)
    assert st_stale.speed_cap_ratio == pytest.approx(0.5)
    _feed_light(
        logic3,
        [LightDetection(LightColor.RED, 0.90, (610.0, 200.0, 670.0, 265.0), estimated_distance_m=10.0)],
        t0=32.0,
        dt=0.1,
    )
    st_cleared = logic3.update([], now=32.1 + LIGHT_VALIDITY_SECONDS + 0.4)
    assert st_cleared.active_color is None
    assert st_cleared.speed_cap_ratio == pytest.approx(1.0)
