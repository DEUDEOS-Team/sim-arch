#!/usr/bin/env python3
"""Regression tests for yuv_dene2 traffic sign gating, planning fixes, and clean SIGINT shutdown."""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from rclpy.executors import ExternalShutdownException

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
elif sys.path[0] != str(_THIS_DIR):
    sys.path.remove(str(_THIS_DIR))
    sys.path.insert(0, str(_THIS_DIR))

import mission_planning_node as mpn  # noqa: E402
import traffic_sign_logic as tsl  # noqa: E402
from deos_algorithms.geojson_mission_reader import MissionPlan, MissionPoint, TaskType  # type: ignore[import-not-found] # noqa: E402
from deos_algorithms.mission_manager import MissionManager  # type: ignore[import-not-found] # noqa: E402
from deos_algorithms.route_graph import Edge, Node as GraphNode, RouteGraph  # type: ignore[import-not-found] # noqa: E402
from geo_utils import wgs84_meters_per_deg  # noqa: E402
from traffic_sign_logic import SignClass, SignDetection, TrafficSignLogic  # noqa: E402

_ROS_NODE_SPECS = [
    ("lane_test_yuv_node.py", "LaneTestYuvNode"),
    ("camera_perception_yuv_node.py", "CameraPerceptionYuvNode"),
    ("lidar_obstacle_node.py", "LidarObstacleNode"),
    ("perception_pipeline_node.py", "PerceptionPipelineNode"),
    ("mission_planning_node.py", "MissionPlanningNode"),
]


class _FakePub:
    def __init__(self) -> None:
        self.messages: list[object] = []

    def publish(self, msg) -> None:
        self.messages.append(msg)


class _FakeLogger:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warns: list[str] = []
        self.errors: list[str] = []

    def info(self, text: str, *args, **kwargs) -> None:
        self.infos.append(str(text))

    def warn(self, text: str, *args, **kwargs) -> None:
        self.warns.append(str(text))

    def warning(self, text: str, *args, **kwargs) -> None:
        self.warns.append(str(text))

    def error(self, text: str, *args, **kwargs) -> None:
        self.errors.append(str(text))


def _feed_sign(
    logic: TrafficSignLogic,
    detections: list[SignDetection],
    *,
    frames: int = 3,
    t0: float = 10.0,
    dt: float = 0.1,
):
    state = None
    for i in range(frames):
        state = logic.update(detections, now=t0 + i * dt)
    return state


def _offset_latlon(lat0: float, lon0: float, east_m: float, north_m: float) -> tuple[float, float]:
    m_lat, m_lon = wgs84_meters_per_deg(lat0)
    return lat0 + north_m / m_lat, lon0 + east_m / m_lon


def _make_graph_4node() -> tuple[RouteGraph, dict[int, tuple[float, float]]]:
    lat0, lon0 = 40.7899, 29.5089
    coords = {
        0: (lat0, lon0),
        1: _offset_latlon(lat0, lon0, 25.0, 0.0),   # east of 0 (bearing ~90)
        2: _offset_latlon(lat0, lon0, 0.0, 30.0),   # north of 0 (bearing ~0)
        3: _offset_latlon(lat0, lon0, 25.0, 30.0),  # northeast corner
    }
    nodes = [GraphNode(id=nid, lat=c[0], lon=c[1]) for nid, c in coords.items()]
    adj = {
        0: [
            Edge(u=0, v=1, cost=25.0, props={}),
            Edge(u=0, v=2, cost=30.0, props={}),
        ],
        1: [
            Edge(u=1, v=3, cost=30.0, props={}),
        ],
        2: [
            Edge(u=2, v=3, cost=25.0, props={}),
            Edge(u=2, v=0, cost=30.0, props={}),
        ],
        3: [],
    }
    return RouteGraph(nodes=nodes, adj=adj), coords


def _make_wp(
    index: int,
    name: str,
    lat: float,
    lon: float,
    task: str = TaskType.CHECKPOINT,
    radius: float = 3.0,
) -> MissionPoint:
    return MissionPoint(
        index=index,
        point_id=index,
        name=name,
        lat=lat,
        lon=lon,
        task=task,
        heading_deg=None,
        speed_limit_ratio=1.0,
        arrival_radius_m=radius,
    )


def _make_mission_node(
    graph: RouteGraph,
    base_plan: MissionPlan,
    active_plan: MissionPlan,
    *,
    heading_deg: float = 90.0,
) -> tuple[mpn.MissionPlanningNode, _FakeLogger, list[float]]:
    n = object.__new__(mpn.MissionPlanningNode)
    now_ref = [100.0]
    n._clock = None
    n._now_s = types.MethodType(lambda self: now_ref[0], n)
    logger = _FakeLogger()
    n.get_logger = lambda: logger

    n._route_graph = graph
    n._base_plan = base_plan
    n._tunnel_mandatory = False
    n._tunnel_edges = set()
    n._tunnel_nodes = set()
    n._tunnel_entered = False
    n._tunnel_passed = False
    n._prev_graph_node = None

    n._park_timeout_s = 180.0
    n._park_require_complete = False
    n._manager = MissionManager(active_plan, park_timeout_s=180.0, park_require_complete_signal=False)
    n._plan_points = list(active_plan.points)

    n._require_go = False
    n._go_ok = True
    n._go_stamp = 100.0
    n._heading_deg = float(heading_deg)
    n._heading_offset = 0.0
    n._heading_is_enu = False
    n._datum_lat_deg = 40.7899
    n._datum_lon_deg = 29.5089
    n._base_to_center_y = -0.675
    n._m_per_deg_lat, n._m_per_deg_lon = wgs84_meters_per_deg(n._datum_lat_deg)
    n._gps_stamp = 100.0
    n._final_odom_stamp = 100.0
    n._odom_lat = None
    n._odom_lon = None
    n._last_turn_dist_m = 999.0
    n._last_ctrl_xy = None

    n._blocked_edges = set()
    n._road_blocked = False
    n._road_blocked_streak = 0
    n._entry_blocked = False
    n._entry_replanned_node = None
    n._mission_idx = 0
    n._last_turn_replan_sig = ""
    n._last_turn_replan_t = 0.0
    n._route_unstable_until = 0.0
    n._no_route_until = 0.0
    n._route_unstable_logged = False

    n._turn_active = False
    n._turn_is_roundabout = False
    n._turn_rb_exit_idx = None
    n._turn_wp_index = None
    n._turn_path = None
    n._turn_path_origin = None
    n._turn_arc_s_exit = 0.0
    n._turn_arc_s_here = 0.0
    n._turn_engage_dist = None
    n._turn_is_right = False
    n._turn_suppress_priority = False
    n._curve_skip_logged_idx = -1
    n._rb_keys = set()
    n._rb_center_ll = None
    n._rb_node_radius_m = 0.0

    n._min_dist_to_wp = float("inf")
    n._min_dist_wp_idx = -1
    n._last_offroute_replan_t = 0.0

    n._turn_perm = None
    n._replanned_restr_sig = None
    n._replanned_restr_node = None
    n._restr_junction = None
    n._restr_junction_min_d = float("inf")
    n._turn_perm_ignore_until = -float("inf")
    n._turn_perm_origin = None
    n._turn_perm_origin_sig = None

    n._maneuver_active = False
    n._durak_phase = "idle"
    n._durak_entry_heading = float(heading_deg)
    n._durak_hold_until = -float("inf")
    n._durak_engaged = False
    n._durak_min_wp_d = float("inf")

    n._last_steering = 0.0
    n._last_speed = 0.0
    n._last_task = ""
    n._last_arrived = False
    n._last_park_mode = False
    n._last_park_remaining = 0.0

    n._pub_steer = _FakePub()
    n._pub_speed = _FakePub()
    n._pub_task = _FakePub()
    n._pub_arrived = _FakePub()
    n._pub_park_mode = _FakePub()
    n._pub_park_remaining = _FakePub()
    n._pub_turn_active = _FakePub()
    n._pub_intersection_passed = _FakePub()
    n._pub_maneuver = _FakePub()
    return n, logger, now_ref


def test_import_priority_loads_yuv_dene2_traffic_sign_logic() -> None:
    """Importing perception_pipeline_node from yuv_dene2 must load yuv_dene2/traffic_sign_logic.py
    and alias deos_algorithms.traffic_sign_logic to it, even if araba/lib/araba is on sys.path."""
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
    araba_lib = next((p for p in araba_lib_candidates if (p / "traffic_sign_logic.py").exists()), None)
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
import traffic_sign_logic
import deos_algorithms.traffic_sign_logic as dtsl

expected_tsl = (Path(yuv_dir) / "traffic_sign_logic.py").resolve()

assert Path(perception_pipeline_node.__file__).resolve() == expected_ppn, perception_pipeline_node.__file__
assert Path(traffic_sign_logic.__file__).resolve() == expected_tsl, traffic_sign_logic.__file__
assert Path(dtsl.__file__).resolve() == expected_tsl, dtsl.__file__
assert dtsl is traffic_sign_logic
assert perception_pipeline_node.TrafficSignLogic is traffic_sign_logic.TrafficSignLogic
assert hasattr(traffic_sign_logic, "NO_ENTRY_TRIGGER_DISTANCE_M")
assert "araba/lib/araba" not in str(Path(traffic_sign_logic.__file__).resolve())
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess import check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_no_entry_distant_sign_ignored() -> None:
    """Distant NO_ENTRY (>8m) or small unmeasured bbox (h<42px) must be ignored."""
    logic_dist = TrafficSignLogic()
    far_det = SignDetection(
        class_name=SignClass.NO_ENTRY,
        confidence=0.92,
        bbox_px=(500.0, 200.0, 560.0, 260.0),
        estimated_distance_m=14.0,
    )
    st_far = _feed_sign(logic_dist, [far_det])
    assert st_far.entry_blocked is False
    assert st_far.must_stop_soon is False
    assert st_far.speed_cap_ratio == pytest.approx(1.0)

    logic_small = TrafficSignLogic()
    small_det = SignDetection(
        class_name=SignClass.NO_ENTRY,
        confidence=0.92,
        bbox_px=(500.0, 200.0, 524.0, 224.0),  # h = 24 < 42
        estimated_distance_m=None,
    )
    st_small = _feed_sign(logic_small, [small_det])
    assert st_small.entry_blocked is False
    assert st_small.must_stop_soon is False
    assert st_small.speed_cap_ratio == pytest.approx(1.0)


def test_no_entry_roundabout_and_keep_right_suppressed() -> None:
    """Reproduces log: girilmez(0.89) + doner kavsak(0.85) + sağdan gidiniz(0.87) -> suppressed."""
    logic = TrafficSignLogic()
    dets = [
        SignDetection("girilmez", 0.89, (500.0, 200.0, 560.0, 260.0), estimated_distance_m=4.5),
        SignDetection("doner kavsak", 0.85, (600.0, 200.0, 660.0, 260.0), estimated_distance_m=5.0),
        SignDetection("sağdan gidiniz", 0.87, (700.0, 200.0, 760.0, 260.0), estimated_distance_m=5.0),
    ]
    st = _feed_sign(logic, dets)
    assert st.must_stop_soon is False
    assert st.entry_blocked is False

    # Also verify each suppressor individually even at hard-stop distance
    for suppressor in ("doner kavsak", "sağdan gidiniz"):
        l_single = TrafficSignLogic()
        st_single = _feed_sign(
            l_single,
            [
                SignDetection("girilmez", 0.89, (500.0, 200.0, 560.0, 260.0), estimated_distance_m=2.5),
                SignDetection(suppressor, 0.86, (620.0, 200.0, 680.0, 260.0), estimated_distance_m=4.0),
            ],
        )
        assert st_single.must_stop_soon is False
        assert st_single.entry_blocked is False


def test_no_entry_close_slows_and_replans_without_deadlock() -> None:
    """Close NO_ENTRY: 6.0m triggers entry_blocked + speed cap <=0.35 without stop; 2.5m adds hard stop."""
    logic = TrafficSignLogic()
    det_6m = SignDetection(
        class_name=SignClass.NO_ENTRY,
        confidence=0.90,
        bbox_px=(500.0, 200.0, 560.0, 260.0),
        estimated_distance_m=6.0,
    )
    st_6m = _feed_sign(logic, [det_6m])
    assert st_6m.entry_blocked is True
    assert st_6m.must_stop_soon is False
    assert st_6m.speed_cap_ratio <= 0.35

    det_2_5m = SignDetection(
        class_name=SignClass.NO_ENTRY,
        confidence=0.90,
        bbox_px=(500.0, 200.0, 570.0, 270.0),
        estimated_distance_m=2.5,
    )
    st_2_5m = logic.update([det_2_5m], now=10.3)
    assert st_2_5m.entry_blocked is True
    assert st_2_5m.must_stop_soon is True
    assert st_2_5m.speed_cap_ratio <= 0.35

    # Unknown distance with large bbox (h=50 >= 42) slows and replans without deadlocking in hard stop
    logic_unknown = TrafficSignLogic()
    st_unknown = _feed_sign(
        logic_unknown,
        [SignDetection(SignClass.NO_ENTRY, 0.90, (500.0, 200.0, 550.0, 250.0), estimated_distance_m=None)],
    )
    assert st_unknown.entry_blocked is True
    assert st_unknown.must_stop_soon is False
    assert st_unknown.speed_cap_ratio <= 0.35


def test_mission_planning_entry_blocked_does_not_permanently_pollute_blocked_edges(monkeypatch) -> None:
    """Repeated _entry_blocked=True must keep _blocked_edges empty and replan at most once per cur_node."""
    graph, coords = _make_graph_4node()
    base_plan = MissionPlan(
        points=[
            _make_wp(0, "start", *coords[0], TaskType.START),
            _make_wp(1, "goal", *coords[3], TaskType.CHECKPOINT),
        ]
    )
    init_plan = MissionPlan(
        points=[
            _make_wp(0, "n1", *coords[1], TaskType.CHECKPOINT),
            _make_wp(1, "goal", *coords[3], TaskType.CHECKPOINT),
        ]
    )
    node, _, now_ref = _make_mission_node(graph, base_plan, init_plan, heading_deg=90.0)

    calls: list[set[tuple[int, int]]] = []
    real_route = mpn.route_remaining_mission_via_graph

    def spy_route(*args, **kwargs):
        calls.append(set(kwargs.get("blocked_edges") or set()))
        return real_route(*args, **kwargs)

    monkeypatch.setattr(mpn, "route_remaining_mission_via_graph", spy_route)

    # Repeated perception ticks at cur_node=0 with _entry_blocked=True
    for _ in range(4):
        node._entry_blocked = True
        now_ref[0] += 0.2
        node._step_control(*coords[0])

    assert node._blocked_edges == set()
    assert len(calls) == 1
    assert calls[0] == {(0, 1)}
    assert node._entry_replanned_node == 0

    # Advancing to a different node (cur_node=2) allows one replan there too, still without polluting _blocked_edges
    for _ in range(3):
        node._entry_blocked = True
        now_ref[0] += 0.2
        node._step_control(*coords[2])

    assert node._blocked_edges == set()
    assert len(calls) == 2
    assert node._entry_replanned_node == 2

    # Even if route planner returns empty (no_route), repeated _entry_blocked=True at same node does not storm or pollute
    node2, _, now_ref2 = _make_mission_node(graph, base_plan, init_plan, heading_deg=90.0)
    no_route_calls = 0

    def fake_no_route(*args, **kwargs):
        nonlocal no_route_calls
        no_route_calls += 1
        return MissionPlan(points=[])

    monkeypatch.setattr(mpn, "route_remaining_mission_via_graph", fake_no_route)
    for _ in range(4):
        node2._entry_blocked = True
        now_ref2[0] += 5.0  # past NO_ROUTE_COOLDOWN_S
        node2._step_control(*coords[0])

    assert node2._blocked_edges == set()
    assert no_route_calls == 1
    assert node2._entry_replanned_node == 0


def test_mission_planning_durak_maneuver_suppresses_turn_replan(monkeypatch) -> None:
    """During _durak_phase='giris' with rotated heading & restrictive turn_perm, replan/no_route must not trigger."""
    lat0, lon0 = 40.7899, 29.5089
    n0_ll = (lat0, lon0)
    n1_ll = _offset_latlon(lat0, lon0, 2.5, 4.3)    # ~5m at bearing ~30 deg (left relative to heading 120)
    n2_ll = _offset_latlon(lat0, lon0, 17.3, -10.0)  # ~20m at bearing ~120 deg (straight relative to 120)
    graph = RouteGraph(
        nodes=[
            GraphNode(id=0, lat=n0_ll[0], lon=n0_ll[1]),
            GraphNode(id=1, lat=n1_ll[0], lon=n1_ll[1]),
            GraphNode(id=2, lat=n2_ll[0], lon=n2_ll[1]),
        ],
        adj={
            0: [
                Edge(u=0, v=1, cost=5.0, props={}),
                Edge(u=0, v=2, cost=20.0, props={}),
            ],
            1: [],
            2: [],
        },
    )
    base_plan = MissionPlan(
        points=[
            _make_wp(0, "start", *n0_ll, TaskType.START),
            _make_wp(1, "durak", *n1_ll, TaskType.STOP),
            _make_wp(2, "goal", *n2_ll, TaskType.CHECKPOINT),
        ]
    )
    active_plan = MissionPlan(
        points=[
            _make_wp(0, "durak", *n1_ll, TaskType.STOP),
            _make_wp(1, "goal", *n2_ll, TaskType.CHECKPOINT),
        ]
    )
    node, logger, now_ref = _make_mission_node(graph, base_plan, active_plan, heading_deg=120.0)
    node._durak_phase = "giris"
    node._durak_entry_heading = 90.0  # delta=+30 deg (< DURAK_TURN_DEG=42), stays in giris
    node._turn_perm = {"left": False, "straight": True, "right": True, "forced_direction": None}

    calls = 0

    def spy_no_route(*args, **kwargs):
        nonlocal calls
        calls += 1
        return MissionPlan(points=[])

    monkeypatch.setattr(mpn, "route_remaining_mission_via_graph", spy_no_route)

    for _ in range(3):
        now_ref[0] += 0.2
        node._step_control(*n0_ll)

    assert calls == 0
    assert not any("no_route" in msg for msg in logger.errors)
    assert node._durak_phase == "giris"
    assert node._maneuver_active is True

    # Confirm that once _durak_phase returns to "idle", the exact same state triggers replan
    node._durak_phase = "idle"
    now_ref[0] += 0.2
    node._step_control(*n0_ll)
    assert calls == 1


def test_turn_blocked_edges_never_blocks_single_exit_or_all_exits() -> None:
    """_turn_blocked_edges must return empty set for single-exit nodes and when all exits would be blocked."""
    lat0, lon0 = 40.7899, 29.5089
    north_ll = _offset_latlon(lat0, lon0, 0.0, 20.0)   # bearing 0 deg
    east_ll = _offset_latlon(lat0, lon0, 20.0, 0.0)    # bearing 90 deg

    # 1) Single-exit node (edge 0->1 going north, forced right) -> must NOT block sole exit
    single_graph = RouteGraph(
        nodes=[
            GraphNode(id=0, lat=lat0, lon=lon0),
            GraphNode(id=1, lat=north_ll[0], lon=north_ll[1]),
        ],
        adj={0: [Edge(u=0, v=1, cost=20.0, props={})], 1: []},
    )
    node = object.__new__(mpn.MissionPlanningNode)
    node._route_graph = single_graph
    node._turn_perm = {"left": False, "straight": False, "right": True, "forced_direction": "right"}
    assert node._turn_blocked_edges(cur_node=0, heading_deg=0.0) == set()

    # 2) Multi-exit node where forced_direction="left" would block both straight(0->1) and right(0->2)
    multi_graph = RouteGraph(
        nodes=[
            GraphNode(id=0, lat=lat0, lon=lon0),
            GraphNode(id=1, lat=north_ll[0], lon=north_ll[1]),
            GraphNode(id=2, lat=east_ll[0], lon=east_ll[1]),
        ],
        adj={
            0: [
                Edge(u=0, v=1, cost=20.0, props={}),
                Edge(u=0, v=2, cost=20.0, props={}),
            ],
            1: [],
            2: [],
        },
    )
    node._route_graph = multi_graph
    node._turn_perm = {"left": True, "straight": False, "right": False, "forced_direction": "left"}
    assert node._turn_blocked_edges(cur_node=0, heading_deg=0.0) == set()

    # 3) Multi-exit node where one exit remains open (straight allowed, right forbidden) -> blocks only (0, 2)
    node._turn_perm = {"left": True, "straight": True, "right": False, "forced_direction": None}
    assert node._turn_blocked_edges(cur_node=0, heading_deg=0.0) == {(0, 2)}


def test_clean_shutdown_handlers_catch_external_shutdown(monkeypatch) -> None:
    """All 5 standalone ROS nodes must catch ExternalShutdownException and finish with try_shutdown."""
    import importlib

    for filename, cls_name in _ROS_NODE_SPECS:
        path = _THIS_DIR / filename
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        # 1) AST check: imports ExternalShutdownException and main() catches it + calls try_shutdown()
        imported_ese = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "rclpy.executors"
            and any(alias.name == "ExternalShutdownException" for alias in node.names)
            for node in ast.walk(tree)
        )
        assert imported_ese, f"{filename} missing 'from rclpy.executors import ExternalShutdownException'"

        main_fn = next(
            (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"),
            None,
        )
        assert main_fn is not None, f"{filename} missing main()"

        caught_names: set[str] = set()
        called_attrs: list[str] = []
        for sub in ast.walk(main_fn):
            if isinstance(sub, ast.ExceptHandler) and sub.type is not None:
                for tnode in ast.walk(sub.type):
                    if isinstance(tnode, ast.Name):
                        caught_names.add(tnode.id)
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id == "rclpy":
                    called_attrs.append(sub.func.attr)

        assert "ExternalShutdownException" in caught_names, f"{filename} main() does not catch ExternalShutdownException"
        assert "try_shutdown" in called_attrs, f"{filename} main() does not call rclpy.try_shutdown()"
        assert "shutdown" not in called_attrs, f"{filename} main() must use try_shutdown(), not shutdown()"

        # 2) Runtime check: spin raising ExternalShutdownException exits main() cleanly via try_shutdown()
        mod = importlib.import_module(path.stem)
        events: list[str] = []

        class _DummyNode:
            _show_dashboard = False

            def close(self):
                events.append("close")

            def destroy_node(self):
                events.append("destroy_node")

        monkeypatch.setattr(mod, cls_name, _DummyNode)
        monkeypatch.setattr(mod.rclpy, "init", lambda args=None: events.append("init"))
        monkeypatch.setattr(
            mod.rclpy,
            "spin",
            lambda _node: (_ for _ in ()).throw(ExternalShutdownException()),
        )
        monkeypatch.setattr(mod.rclpy, "try_shutdown", lambda: events.append("try_shutdown"))
        monkeypatch.setattr(
            mod.rclpy,
            "shutdown",
            lambda: (_ for _ in ()).throw(AssertionError(f"{filename} called rclpy.shutdown()")),
        )
        if hasattr(mod, "cv2"):
            monkeypatch.setattr(mod.cv2, "destroyAllWindows", lambda: None)

        mod.main([])
        assert "init" in events
        assert "destroy_node" in events
        assert "try_shutdown" in events
