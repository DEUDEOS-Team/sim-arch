import os
import site
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

_SIM_DIR = os.path.dirname(os.path.abspath(__file__))

SPAWN_X, SPAWN_Y, SPAWN_Z, SPAWN_YAW = 45.31, 16.0, 0.10, 1.58
SAHA_SPAWN = {"x": -38.53, "y": -0.91, "z": 0.10, "yaw": -0.85}
DATUM_LAT, DATUM_LON = 40.7899, 29.5089


def _resolved_world_cfg(context):
    pkg_share = get_package_share_directory("araba")
    world = context.launch_configurations.get("world", "benim_dunyam.sdf")
    is_saha = "saha" in os.path.basename(world).lower()

    def _pick(key, default_val):
        v = context.launch_configurations.get(key, "auto")
        return default_val if (not v or v == "auto") else v

    if is_saha:
        mf = _pick("mission_file", os.path.join(pkg_share, "missions", "saha_deneme_gorev.geojson"))
        cf = _pick("centerlines_file", os.path.join(pkg_share, "missions", "map_islenmis.geojson"))
        sx = float(_pick("spawn_x", str(SAHA_SPAWN["x"])))
        sy = float(_pick("spawn_y", str(SAHA_SPAWN["y"])))
        sz = float(_pick("spawn_z", str(SAHA_SPAWN["z"])))
        syaw = float(_pick("spawn_yaw", str(SAHA_SPAWN["yaw"])))
    else:
        mf = _pick("mission_file", os.path.join(pkg_share, "missions", "teknofest_gorev.geojson"))
        cf = _pick("centerlines_file", os.path.join(pkg_share, "missions", "teknofest_centerlines.geojson"))
        sx = float(_pick("spawn_x", str(SPAWN_X)))
        sy = float(_pick("spawn_y", str(SPAWN_Y)))
        sz = float(_pick("spawn_z", str(SPAWN_Z)))
        syaw = float(_pick("spawn_yaw", str(SPAWN_YAW)))
    world_name = os.path.splitext(os.path.basename(world))[0]
    return mf, cf, sx, sy, sz, syaw, world_name


def _make_ekf_nodes(context):
    pkg_share = get_package_share_directory("araba")
    ekf_config_path = os.path.join(pkg_share, "config", "ekf.yaml")
    _, _, sx, sy, sz, syaw, _ = _resolved_world_cfg(context)
    return [
        Node(
            package="robot_localization",
            executable="navsat_transform_node",
            name="navsat_transform_node",
            output="screen",
            parameters=[
                ekf_config_path,
                {
                    "use_sim_time": True,
                    "datum": [DATUM_LAT, DATUM_LON, syaw],
                    "wait_for_datum": True,
                },
            ],
            remappings=[
                ("gps/fix", "/gps/fix"),
                ("imu", "/imu/data"),
                ("odometry/filtered", "/localization/odom/final"),
                ("odometry/gps", "/odometry/gps"),
            ],
        ),
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            output="screen",
            parameters=[ekf_config_path, {"use_sim_time": True}],
            remappings=[("odometry/filtered", "/localization/odom/final")],
        ),
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory("araba")
    ws_root = os.path.abspath(os.path.join(pkg_share, "..", "..", "..", ".."))
    gz_resource_paths_base = [
        os.path.dirname(pkg_share),
        os.path.join(pkg_share, "models"),
    ]
    legacy_models = os.path.join(ws_root, "otonom_projem", "models")
    if os.path.isdir(legacy_models):
        gz_resource_paths_base.append(legacy_models)
    bundled_models = os.path.join(_SIM_DIR, "ros2_ws", "otonom_projem", "models")
    if os.path.isdir(bundled_models) and bundled_models not in gz_resource_paths_base:
        gz_resource_paths_base.append(bundled_models)
    existing_gz_path = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    if existing_gz_path:
        gz_resource_paths_base.append(existing_gz_path)
    gz_resource_path_ogre2 = ":".join(gz_resource_paths_base)
    gz_resource_path_ogre = ":".join([os.path.join(_SIM_DIR, "models")] + gz_resource_paths_base)

    gz_plugin_paths = [os.path.join(_SIM_DIR, "plugins")]
    orig_tl_build = os.path.join(pkg_share, "models", "traffic_light", "build")
    if os.path.isdir(orig_tl_build) and orig_tl_build not in gz_plugin_paths:
        gz_plugin_paths.append(orig_tl_build)
    existing_plugin_path = os.environ.get("GZ_SIM_SYSTEM_PLUGIN_PATH", "")
    if existing_plugin_path:
        for p in existing_plugin_path.split(":"):
            if p and p not in gz_plugin_paths:
                gz_plugin_paths.append(p)
    user_gz_plugins = os.path.expanduser("~/.gz/sim/plugins")
    if os.path.isdir(user_gz_plugins) and user_gz_plugins not in gz_plugin_paths:
        gz_plugin_paths.append(user_gz_plugins)
    gz_plugin_path = ":".join(gz_plugin_paths)

    fastdds_profiles_file = os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE", "").strip()
    if not fastdds_profiles_file:
        fastdds_profiles_file = os.path.join(_SIM_DIR, "fastdds_shm.xml")
    rmw_fastrtps_use_qos_from_xml = os.environ.get("RMW_FASTRTPS_USE_QOS_FROM_XML", "").strip()
    if not rmw_fastrtps_use_qos_from_xml:
        rmw_fastrtps_use_qos_from_xml = "0"

    world_path = PathJoinSubstitution([FindPackageShare("araba"), "worlds", LaunchConfiguration("world")])
    urdf_path = PathJoinSubstitution([FindPackageShare("araba"), "urdf", "araba.urdf"])
    rviz_config = os.path.join(pkg_share, "config", "lidar_view.rviz")
    detection_model_path = os.path.join(pkg_share, "models", "onnx", "detection.onnx")
    lane_model_path = os.path.join(pkg_share, "models", "onnx", "model.onnx")

    low_spec = LaunchConfiguration("low_spec")
    rviz = LaunchConfiguration("rviz")
    robot_description = ParameterValue(
        Command(["xacro ", urdf_path, " low_spec:=", low_spec]),
        value_type=str,
    )

    headless = LaunchConfiguration("headless")
    gui_config = LaunchConfiguration("gui_config")
    manuel = LaunchConfiguration("manuel")
    localization = LaunchConfiguration("localization")
    render_engine = LaunchConfiguration("render_engine")
    gz_resource_path = PythonExpression(
        [
            repr(gz_resource_path_ogre2),
            " if '",
            render_engine,
            "'.strip().lower() == 'ogre2' else ",
            repr(gz_resource_path_ogre),
        ]
    )
    use_ekf = IfCondition(PythonExpression(["'", localization, "' == 'ekf'"]))
    use_rviz = IfCondition(
        PythonExpression(["'", rviz, "'.lower() == 'true' and '", headless, "'.lower() != 'true'"])
    )
    wsl_nvidia_adapter = LaunchConfiguration("wsl_nvidia_adapter")
    use_wsl_nv = IfCondition(
        PythonExpression(["'", wsl_nvidia_adapter, "'.lower() == 'true'"])
    )

    user_site = os.path.join(
        os.path.expanduser("~"),
        ".local",
        "lib",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages",
    )
    site_roots = [user_site]
    try:
        for sp in site.getsitepackages():
            if sp and sp not in site_roots:
                site_roots.append(sp)
    except Exception:
        pass
    ld_dirs = []
    for sp in site_roots:
        nvidia_base = os.path.join(sp, "nvidia")
        if os.path.isdir(nvidia_base):
            for d in sorted(os.listdir(nvidia_base)):
                libdir = os.path.join(nvidia_base, d, "lib")
                if os.path.isdir(libdir) and libdir not in ld_dirs:
                    ld_dirs.append(libdir)
        for trt_dir_name in ("tensorrt_libs", "tensorrt_cu12_libs"):
            trt_libs = os.path.join(sp, trt_dir_name)
            if os.path.isdir(trt_libs) and trt_libs not in ld_dirs:
                ld_dirs.append(trt_libs)
    existing_ld = [
        p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p and p not in ld_dirs
    ]
    ld_library_path = ":".join(ld_dirs + existing_ld)

    def _make_spawn_and_stack(context):
        _, _, sx, sy, sz, syaw, _ = _resolved_world_cfg(context)
        spawn_node = Node(
            package="ros_gz_sim",
            executable="create",
            output="screen",
            arguments=[
                "-name",
                "araba",
                "-topic",
                "robot_description",
                "-x",
                str(sx),
                "-y",
                str(sy),
                "-z",
                str(sz),
                "-Y",
                str(syaw),
            ],
        )
        return [
            spawn_node,
            RegisterEventHandler(
                OnProcessExit(target_action=spawn_node, on_exit=_make_post_spawn_nodes(context))
            ),
        ]

    def _make_post_spawn_nodes(context):
        mf, cf, sx, sy, sz, syaw, world_name = _resolved_world_cfg(context)
        is_ekf = context.launch_configurations.get("localization", "final_odom") == "ekf"
        is_low_spec = context.launch_configurations.get("low_spec", "false").lower() == "true"
        show_win = context.launch_configurations.get("show_window", "false").lower() == "true"
        show_det_win = context.launch_configurations.get("show_det_window", "false").lower() == "true"
        show_dash = context.launch_configurations.get("show_dashboard", "false").lower() == "true"
        npu_host = context.launch_configurations.get("npu_host", "").strip()
        npu_port = int(context.launch_configurations.get("npu_port", "5555"))
        draw_scale = float(context.launch_configurations.get("draw_scale", "1.0"))
        gpu_provider = context.launch_configurations.get("gpu_provider", "auto").strip() or "auto"
        trt_fp16 = context.launch_configurations.get("trt_fp16", "true").lower() == "true"
        det_every_n = max(1, int(context.launch_configurations.get("det_every_n", "1")))
        rtf_cfg = context.launch_configurations.get("real_time_factor", "auto").strip().lower()
        if rtf_cfg and rtf_cfg != "auto":
            rtf_val = max(0.05, float(rtf_cfg))
            upd_rate = max(5, int(round(rtf_val / 0.01)))
            physics_req = f"max_step_size: 0.01 real_time_factor: {rtf_val} real_time_update_rate: {upd_rate}"
        else:
            physics_req = (
                "max_step_size: 0.01 real_time_factor: 0.35 real_time_update_rate: 35"
                if is_low_spec
                else "max_step_size: 0.01 real_time_factor: 0.5 real_time_update_rate: 50"
            )

        det_cmd = [
            "python3",
            os.path.join(_SIM_DIR, "camera_perception_yuv_node.py"),
            "--ros-args",
            "-p",
            "use_sim_time:=true",
            "-p",
            f"model_path:={detection_model_path}",
            "-p",
            f"show_window:={'true' if show_det_win else 'false'}",
            "-p",
            f"onnx_threads:={2 if is_low_spec else 0}",
            "-p",
            f"process_every_n:={2 if is_low_spec else det_every_n}",
            "-p",
            f"min_infer_interval_s:={0.25 if npu_host else (0.45 if is_low_spec else 0.0)}",
            "-p",
            f"remote_port:={npu_port}",
            "-p",
            "remote_model:=det",
            "-p",
            f"gpu_provider:={gpu_provider}",
            "-p",
            f"trt_fp16:={'true' if trt_fp16 else 'false'}",
        ]
        if npu_host:
            det_cmd.extend(["-p", f"remote_host:={npu_host}"])

        lane_cmd = [
            "python3",
            os.path.join(_SIM_DIR, "lane_test_yuv_node.py"),
            "--ros-args",
            "-p",
            "use_sim_time:=true",
            "-p",
            "camera_topic:=/camera/image",
            "-p",
            f"model_path:={lane_model_path}",
            "-p",
            f"show_window:={'true' if show_win else 'false'}",
            "-p",
            f"onnx_threads:={4 if is_low_spec else 0}",
            "-p",
            "min_infer_interval_s:=0.0",
            "-p",
            f"remote_port:={npu_port}",
            "-p",
            "remote_model:=lane",
            "-p",
            f"draw_scale:={draw_scale}",
            "-p",
            f"gpu_provider:={gpu_provider}",
            "-p",
            f"trt_fp16:={'true' if trt_fp16 else 'false'}",
        ]
        if npu_host:
            lane_cmd.extend(["-p", f"remote_host:={npu_host}"])

        lidar_cmd = [
            "python3",
            os.path.join(_SIM_DIR, "lidar_obstacle_node.py"),
            "--ros-args",
            "-p",
            "use_sim_time:=true",
            "-p",
            f"datum_lat:={DATUM_LAT}",
            "-p",
            f"datum_lon:={DATUM_LON}",
            "-p",
            f"centerlines_file:={cf}",
        ]

        pipeline_cmd = [
            "python3",
            os.path.join(_SIM_DIR, "perception_pipeline_node.py"),
            "--ros-args",
            "-r",
            "__node:=perception_pipeline_node",
            "-p",
            "use_sim_time:=true",
            "-p",
            f"show_dashboard:={'true' if show_dash else 'false'}",
            "-p",
            "enable_slalom:=false",
        ]

        planning_cmd = [
            "python3",
            os.path.join(_SIM_DIR, "mission_planning_node.py"),
            "--ros-args",
            "-r",
            "__node:=mission_planning_node",
            "-p",
            "use_sim_time:=true",
            "-p",
            f"mission_file:={mf}",
            "-p",
            f"centerlines_file:={cf}",
            "-p",
            f"datum_lat:={DATUM_LAT}",
            "-p",
            f"datum_lon:={DATUM_LON}",
            "-p",
            "require_go_signal:=false",
            "-p",
            "heading_source:=final_odom",
            "-p",
            "heading_is_enu_yaw:=true",
            "-p",
            "final_odom_topic:=/localization/odom/final",
            "-p",
            "gps_fix_topic:=/gps/fix",
            "-p",
            "imu_topic:=/imu/data",
            "-p",
            "perception_turn_permissions_topic:=/perception/turn_permissions",
            "-p",
            "perception_decision_debug_topic:=/perception/decision_debug",
            "-p",
            "perception_park_complete_topic:=/perception/park_complete",
            "-p",
            "planning_steering_topic:=/planning/steering_ref",
            "-p",
            "planning_speed_topic:=/planning/speed_limit",
            "-p",
            "planning_current_task_topic:=/planning/current_task",
            "-p",
            "planning_arrived_topic:=/planning/arrived",
            "-p",
            "planning_park_mode_topic:=/planning/park_mode",
            "-p",
            "planning_park_remaining_topic:=/planning/park_remaining_s",
        ]

        actions = [
            bridge_node,
            ExecuteProcess(cmd=det_cmd, output="screen"),
            ExecuteProcess(cmd=lane_cmd, output="screen"),
            ExecuteProcess(cmd=lidar_cmd, output="screen"),
            Node(
                package="araba",
                executable="avoidance_node.py",
                name="avoidance_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "centerlines_file": cf,
                        "datum_lat": DATUM_LAT,
                        "datum_lon": DATUM_LON,
                    }
                ],
            ),
            ExecuteProcess(cmd=pipeline_cmd, output="screen"),
            ExecuteProcess(cmd=planning_cmd, output="screen"),
            Node(
                package="araba",
                executable="autonomous_control_node.py",
                name="autonomous_control_node",
                output="screen",
                condition=UnlessCondition(manuel),
                remappings=[("/cmd_vel", "/cmd_vel_lane")],
                parameters=[{"use_sim_time": True, "cam_width": 1280.0, "speed_scale": 8.0}],
            ),
            Node(
                package="araba",
                executable="vehicle_controller_node.py",
                name="vehicle_controller_node",
                output="screen",
                condition=UnlessCondition(manuel),
                parameters=[{"use_sim_time": True}],
            ),
            Node(
                package="araba",
                executable="speed_controller_node",
                name="speed_controller_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "start_delay_s": ParameterValue(
                            PythonExpression(["0.0 if '", manuel, "'.lower() == 'true' else 10.0"]),
                            value_type=float,
                        ),
                    }
                ],
            ),
            Node(
                package="araba",
                executable="keyboard_teleop",
                name="keyboard_teleop",
                output="screen",
                condition=IfCondition(manuel),
                parameters=[{"use_sim_time": True}],
                remappings=[("/cmd_vel", "/cmd_vel_raw")],
            ),
            ExecuteProcess(
                cmd=[
                    "gz",
                    "service",
                    "-s",
                    f"/world/{world_name}/set_physics",
                    "--reqtype",
                    "gz.msgs.Physics",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    "5000",
                    "--req",
                    physics_req,
                ],
                output="screen",
            ),
        ]
        if is_ekf:
            actions.extend(_make_ekf_nodes(context))
        else:
            actions.append(
                Node(
                    package="araba",
                    executable="final_odom_node.py",
                    name="final_odom_node",
                    output="screen",
                    parameters=[
                        {
                            "use_sim_time": True,
                            "spawn_x": sx,
                            "spawn_y": sy,
                            "spawn_z": sz,
                            "spawn_yaw": syaw,
                            "datum_lat": DATUM_LAT,
                            "datum_lon": DATUM_LON,
                            "datum_alt": 30.0,
                            "publish_tf": True,
                        }
                    ],
                )
            )
        return actions

    spawn_and_post_stack = OpaqueFunction(function=_make_spawn_and_stack)

    bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        remappings=[("/model/araba/joint_state", "/joint_states")],
        parameters=[{"use_sim_time": True}],
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
            "/lidar/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/lidar/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
            "/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
            "/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU",
            "/gps/fix@sensor_msgs/msg/NavSatFix[gz.msgs.NavSat",
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/model/araba/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model",
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument(
                "gui_config",
                default_value=os.path.join(_SIM_DIR, "gz_gui_light.config"),
            ),
            DeclareLaunchArgument("render_engine", default_value="ogre2"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("low_spec", default_value="false"),
            DeclareLaunchArgument("manuel", default_value="false"),
            DeclareLaunchArgument("show_window", default_value="false"),
            DeclareLaunchArgument("show_det_window", default_value="false"),
            DeclareLaunchArgument("show_dashboard", default_value="false"),
            DeclareLaunchArgument("npu_host", default_value=""),
            DeclareLaunchArgument("npu_port", default_value="5555"),
            DeclareLaunchArgument("draw_scale", default_value="1.0"),
            DeclareLaunchArgument("mission_file", default_value="auto"),
            DeclareLaunchArgument("centerlines_file", default_value="auto"),
            DeclareLaunchArgument("world", default_value="benim_dunyam.sdf"),
            DeclareLaunchArgument("localization", default_value="final_odom"),
            DeclareLaunchArgument("spawn_x", default_value="auto"),
            DeclareLaunchArgument("spawn_y", default_value="auto"),
            DeclareLaunchArgument("spawn_z", default_value="auto"),
            DeclareLaunchArgument("spawn_yaw", default_value="auto"),
            DeclareLaunchArgument("gpu_provider", default_value="auto"),
            DeclareLaunchArgument("trt_fp16", default_value="true"),
            DeclareLaunchArgument("det_every_n", default_value="1"),
            DeclareLaunchArgument("wsl_nvidia_adapter", default_value="false"),
            DeclareLaunchArgument("real_time_factor", default_value="auto"),
            SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", gz_resource_path),
            SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", gz_plugin_path),
            SetEnvironmentVariable("LD_LIBRARY_PATH", ld_library_path),
            SetEnvironmentVariable("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA", condition=use_wsl_nv),
            SetEnvironmentVariable("FASTRTPS_DEFAULT_PROFILES_FILE", fastdds_profiles_file),
            SetEnvironmentVariable("RMW_FASTRTPS_USE_QOS_FROM_XML", rmw_fastrtps_use_qos_from_xml),
            SetEnvironmentVariable("OMP_NUM_THREADS", "2"),
            SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
            SetEnvironmentVariable("MKL_NUM_THREADS", "1"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    [PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])]
                ),
                launch_arguments={
                    "gz_args": [
                        "-r --render-engine ",
                        render_engine,
                        " ",
                        PythonExpression(["'-s ' if '", headless, "'.lower() == 'true' else ''"]),
                        PythonExpression([
                            "'' if ('", headless, "'.lower() == 'true' or not '", gui_config, "'.strip()) else '--gui-config ' + '", gui_config, "'.strip() + ' '"
                        ]),
                        world_path,
                    ],
                    "on_exit_shutdown": "True",
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(get_package_share_directory("araba"), "launch", "lidarfilters.launch.py")
                ),
                condition=use_ekf,
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                output="screen",
                parameters=[{"robot_description": robot_description, "use_sim_time": True}],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                output="screen",
                condition=use_rviz,
                arguments=["-d", rviz_config],
                parameters=[{"use_sim_time": True}],
            ),
            spawn_and_post_stack,
        ]
    )
