import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


# Aracın dünya çerçevesindeki spawn pozu. final_odom_node bu değerlerle Gazebo'nun
# spawn-göreli /odom ve /imu/data'sını dünya (ENU) koordinatına çevirir — create ile senkron kalmalı.
# URDF base_footprint_joint z=0.18 m olduğundan spawn_z=0.10 -> base_link z=0.28 m (~0.26 m dinlenme).
SPAWN_X, SPAWN_Y, SPAWN_Z, SPAWN_YAW = 45.31, 16.0, 0.10, 1.58
SAHA_SPAWN = {'x': -38.53, 'y': -0.91, 'z': 0.10, 'yaw': -0.85}
# GPS datumu — benim_dunyam.sdf ve saha_dunyasi.sdf içindeki <spherical_coordinates> ile senkron kalmalı.
DATUM_LAT, DATUM_LON = 40.7899, 29.5089


def _resolved_world_cfg(context):
    """world argümanına göre ('saha_dunyasi.sdf' / 'benim_dunyam.sdf') varsayılanları çözer."""
    pkg_share = get_package_share_directory('araba')
    world = context.launch_configurations.get('world', 'benim_dunyam.sdf')
    is_saha = 'saha' in os.path.basename(world).lower()

    def _pick(key, default_val):
        v = context.launch_configurations.get(key, 'auto')
        return default_val if (not v or v == 'auto') else v

    if is_saha:
        mf = _pick('mission_file', os.path.join(pkg_share, 'missions', 'saha_deneme_gorev.geojson'))
        cf = _pick('centerlines_file', os.path.join(pkg_share, 'missions', 'map_islenmis.geojson'))
        sx = float(_pick('spawn_x', str(SAHA_SPAWN['x'])))
        sy = float(_pick('spawn_y', str(SAHA_SPAWN['y'])))
        sz = float(_pick('spawn_z', str(SAHA_SPAWN['z'])))
        syaw = float(_pick('spawn_yaw', str(SAHA_SPAWN['yaw'])))
    else:
        mf = _pick('mission_file', os.path.join(pkg_share, 'missions', 'teknofest_gorev.geojson'))
        cf = _pick('centerlines_file', os.path.join(pkg_share, 'missions', 'teknofest_centerlines.geojson'))
        sx = float(_pick('spawn_x', str(SPAWN_X)))
        sy = float(_pick('spawn_y', str(SPAWN_Y)))
        sz = float(_pick('spawn_z', str(SPAWN_Z)))
        syaw = float(_pick('spawn_yaw', str(SPAWN_YAW)))
    world_name = os.path.splitext(os.path.basename(world))[0]
    return mf, cf, sx, sy, sz, syaw, world_name


def _make_ekf_nodes(context):
    """localization:=ekf iken navsat+EKF düğümlerini spawn pozuyla kurar."""
    if context.launch_configurations.get('localization', 'final_odom') != 'ekf':
        return []
    pkg_share = get_package_share_directory('araba')
    ekf_config_path = os.path.join(pkg_share, 'config', 'ekf.yaml')
    _, _, sx, sy, _, syaw, _ = _resolved_world_cfg(context)
    # robot_localization initial_state: [x y z, roll pitch yaw, vx vy vz,
    #                                    vroll vpitch vyaw, ax ay az]
    initial_state = [sx, sy, 0.0, 0.0, 0.0, syaw,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        Node(
            package='robot_localization',
            executable='navsat_transform_node',
            name='navsat_transform',
            output='screen',
            parameters=[ekf_config_path, {
                'datum': [DATUM_LAT, DATUM_LON, 0.0],
                'yaw_offset': 0.0,
                'magnetic_declination_radians': 0.0,
            }],
            remappings=[
                ('gps/fix', '/gps/fix'),
                ('imu', '/imu/data'),
                # EKF'nin ürettiği güncel konumu dinleyip datum'u düzeltir
                ('odometry/filtered', '/localization/odom/final'),
                # EKF'ye odom0 olarak gidecek metrik GPS çıktısı
                ('odometry/gps', '/odometry/gps'),
            ]),
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[ekf_config_path, {'initial_state': initial_state}],
            remappings=[
                # EKF çıktısını mission_planning'in beklediği topice yönlendir
                ('odometry/filtered', '/localization/odom/final'),
            ]),
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory('araba')
    # Gazebo model/kaynak yolları paket dizininden türetilir (kullanıcı adından bağımsız).
    # pkg_share = <ws>/install/araba/share/araba -> dört üst dizin = workspace kökü
    ws_root = os.path.abspath(os.path.join(pkg_share, '..', '..', '..', '..'))
    gz_resource_paths = [
        os.path.dirname(pkg_share),
        os.path.join(pkg_share, 'models'),
    ]
    legacy_models = os.path.join(ws_root, 'otonom_projem', 'models')
    if os.path.isdir(legacy_models):
        gz_resource_paths.append(legacy_models)
    existing_gz_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    if existing_gz_path:
        gz_resource_paths.append(existing_gz_path)
    gz_resource_path = ':'.join(gz_resource_paths)

    # world:=saha_dunyasi.sdf ile gerçek saha zemininde başlar (worlds/ altındaki dosya adı)
    world_path = PathJoinSubstitution([FindPackageShare('araba'), 'worlds',
                                       LaunchConfiguration('world')])
    urdf_path = PathJoinSubstitution([FindPackageShare('araba'), 'urdf', 'araba.urdf'])
    ekf_config_path = os.path.join(pkg_share, 'config', 'ekf.yaml')
    rviz_config = os.path.join(pkg_share, 'config', 'lidar_view.rviz')
    detection_model_path = os.path.join(pkg_share, 'models', 'onnx', 'detection.onnx')
    # yolov8s-seg şerit modeli (model.onnx); eski model lane_seg.onnx'te yedek
    lane_model_path = os.path.join(pkg_share, 'models', 'onnx', 'model.onnx')

    low_spec = LaunchConfiguration('low_spec')
    rviz = LaunchConfiguration('rviz')
    robot_description = ParameterValue(
        Command(['xacro ', urdf_path, ' low_spec:=', low_spec]),
        value_type=str,
    )

    headless = LaunchConfiguration('headless')
    manuel = LaunchConfiguration('manuel')
    show_window = LaunchConfiguration('show_window')
    localization = LaunchConfiguration('localization')
    render_engine = LaunchConfiguration('render_engine')
    # ekf: robot_localization (navsat+EKF) + KISS-ICP zinciri
    # final_odom: GPS+IMU+odom füzyon node'u
    use_ekf = IfCondition(PythonExpression(["'", localization, "' == 'ekf'"]))
    use_rviz = IfCondition(
        PythonExpression(["'", rviz, "'.lower() == 'true' and '", headless, "'.lower() != 'true'"])
    )
    use_low_spec = IfCondition(PythonExpression(["'", low_spec, "'.lower() == 'true'"]))

    # onnxruntime-gpu için CUDA kütüphane yolları (pip nvidia-*-cu12 paketleri).
    # Terminalde .bashrc source edilmemiş olsa bile GPU bulunsun diye node ortamına eklenir.
    import sys
    nvidia_base = os.path.join(
        os.path.expanduser('~'), '.local', 'lib',
        f'python{sys.version_info.major}.{sys.version_info.minor}',
        'site-packages', 'nvidia',
    )
    ld_dirs = []
    if os.path.isdir(nvidia_base):
        for d in sorted(os.listdir(nvidia_base)):
            libdir = os.path.join(nvidia_base, d, 'lib')
            if os.path.isdir(libdir):
                ld_dirs.append(libdir)
    ld_library_path = ':'.join(ld_dirs + [os.environ.get('LD_LIBRARY_PATH', '')]).rstrip(':')

    def _make_spawn_and_stack(context):
        _, _, sx, sy, sz, syaw, _ = _resolved_world_cfg(context)
        spawn_node = Node(
            package='ros_gz_sim',
            executable='create',
            output='screen',
            arguments=['-name', 'araba', '-topic', 'robot_description',
                       '-x', str(sx), '-y', str(sy),
                       '-z', str(sz), '-Y', str(syaw)],
        )
        return [
            spawn_node,
            RegisterEventHandler(
                OnProcessExit(
                    target_action=spawn_node,
                    on_exit=_make_post_spawn_nodes(context),
                )
            ),
        ]

    def _make_post_spawn_nodes(context):
        mf, cf, sx, sy, sz, syaw, world_name = _resolved_world_cfg(context)
        is_ekf = context.launch_configurations.get('localization', 'final_odom') == 'ekf'
        is_low_spec = context.launch_configurations.get('low_spec', 'false').lower() == 'true'
        # low_spec'te de asil model.onnx kullanilir (4 thread ~127 ms, 6 Hz kameraya yetisir)
        lane_model_active = lane_model_path
        npu_host = context.launch_configurations.get('npu_host', '').strip()
        npu_port = int(context.launch_configurations.get('npu_port', '5555'))
        actions = [
            bridge_node,
            Node(package='araba', executable='camera_perception_node', name='camera_perception_node',
                 output='screen', parameters=[{'use_sim_time': True, 'model_path': detection_model_path,
                                               'show_window': False,
                                               'onnx_threads': 2 if is_low_spec else 0,
                                               'process_every_n': 2 if is_low_spec else 3,
                                               'min_infer_interval_s': 0.0 if npu_host else (0.45 if is_low_spec else 0.0),
                                               'remote_host': npu_host,
                                               'remote_port': npu_port,
                                               'remote_model': 'det'}]),
            Node(package='araba', executable='lane_test_node.py', name='lane_test_node',
                 output='screen', parameters=[{'use_sim_time': True,
                                               'camera_topic': '/camera/image',
                                               'model_path': lane_model_active,
                                               'show_window': show_window,
                                               'onnx_threads': 4 if is_low_spec else 0,
                                               'min_infer_interval_s': 0.0,
                                               'remote_host': npu_host,
                                               'remote_port': npu_port,
                                               'remote_model': 'lane'}]),
            Node(package='araba', executable='lidar_obstacle_node.py', name='lidar_obstacle_node',
                 output='screen', parameters=[{'use_sim_time': True,
                                               'datum_lat': DATUM_LAT,
                                               'datum_lon': DATUM_LON,
                                               'centerlines_file': cf}]),
            Node(package='araba', executable='avoidance_node.py', name='avoidance_node',
                 output='screen', parameters=[{'use_sim_time': True,
                                               'centerlines_file': cf,
                                               'datum_lat': DATUM_LAT,
                                               'datum_lon': DATUM_LON}]),
            Node(package='araba', executable='perception_pipeline_node', name='perception_pipeline_node',
                 output='screen', parameters=[{'use_sim_time': True, 'show_dashboard': False,
                                               'enable_slalom': False}]),
            Node(package='araba', executable='mission_planning_node.py', name='mission_planning_node',
                 output='screen',
                 parameters=[{
                     'use_sim_time': True,
                     'mission_file': mf,
                     'centerlines_file': cf,
                     'datum_lat': DATUM_LAT,
                     'datum_lon': DATUM_LON,
                     'require_go_signal': False,
                     'heading_source': 'final_odom',
                     'heading_is_enu_yaw': True,
                     'final_odom_topic': '/localization/odom/final',
                     'gps_fix_topic': '/gps/fix',
                     'imu_topic': '/imu/data',
                     'perception_turn_permissions_topic': '/perception/turn_permissions',
                     'perception_decision_debug_topic': '/perception/decision_debug',
                     'perception_park_complete_topic': '/perception/park_complete',
                     'planning_steering_topic': '/planning/steering_ref',
                     'planning_speed_topic': '/planning/speed_limit',
                     'planning_current_task_topic': '/planning/current_task',
                     'planning_arrived_topic': '/planning/arrived',
                     'planning_park_mode_topic': '/planning/park_mode',
                     'planning_park_remaining_topic': '/planning/park_remaining_s',
                 }]),
            Node(package='araba', executable='autonomous_control_node.py', name='autonomous_control_node',
                 output='screen', condition=UnlessCondition(manuel),
                 remappings=[('/cmd_vel', '/cmd_vel_lane')],
                 parameters=[{'use_sim_time': True,
                              'cam_width': 1280.0,
                              'speed_scale': 8.0}]),
            Node(package='araba', executable='vehicle_controller_node.py', name='vehicle_controller_node',
                 output='screen', condition=UnlessCondition(manuel),
                 parameters=[{'use_sim_time': True}]),
            Node(package='araba', executable='speed_controller_node', name='speed_controller_node',
                 output='screen', parameters=[{
                     'use_sim_time': True,
                     'start_delay_s': ParameterValue(
                         PythonExpression(["0.0 if '", manuel, "'.lower() == 'true' else 10.0"]),
                         value_type=float,
                     ),
                 }]),
            Node(package='araba', executable='keyboard_teleop', name='keyboard_teleop',
                 output='screen', condition=IfCondition(manuel),
                 parameters=[{'use_sim_time': True}],
                 remappings=[('/cmd_vel', '/cmd_vel_raw')]),
            ExecuteProcess(
                cmd=[
                    'gz', 'service', '-s', f'/world/{world_name}/set_physics',
                    '--reqtype', 'gz.msgs.Physics', '--reptype', 'gz.msgs.Boolean',
                    '--timeout', '3000',
                    '--req', 'max_step_size: 0.01 real_time_factor: 0.35 real_time_update_rate: 35',
                ],
                output='screen',
                condition=use_low_spec,
            ),
        ]
        if is_ekf:
            actions.extend(_make_ekf_nodes(context))
        else:
            actions.append(
                Node(package='araba', executable='final_odom_node.py', name='final_odom_node',
                     output='screen',
                     parameters=[{'use_sim_time': True,
                                  'spawn_x': sx,
                                  'spawn_y': sy,
                                  'spawn_z': sz,
                                  'spawn_yaw': syaw,
                                  'datum_lat': DATUM_LAT,
                                  'datum_lon': DATUM_LON,
                                  'datum_alt': 30.0,
                                  'publish_tf': True}])
            )
        return actions

    spawn_and_post_stack = OpaqueFunction(function=_make_spawn_and_stack)

    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        output='screen',
        remappings=[('/model/araba/joint_state', '/joint_states')],
        parameters=[{'use_sim_time': True}],
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/lidar/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/lidar/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/gps/fix@sensor_msgs/msg/NavSatFix[gz.msgs.NavSat',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/model/araba/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false',
                              description='true ise Gazebo GUI olmadan başlar'),
        DeclareLaunchArgument('render_engine', default_value='ogre2',
                              description='Gazebo render motoru (ogre2 veya ogre)'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='true ise RViz2 açılır (headless:=true iken kapalı kalır)'),
        DeclareLaunchArgument('low_spec', default_value='false',
                              description='true ise VM/CPU için sensör ve fizik oranlarını düşürür'),
        DeclareLaunchArgument('manuel', default_value='false',
                              description='true ise otonom kontrol yerine WASD klavye kontrolü'),
        DeclareLaunchArgument('show_window', default_value='false',
                              description='true ise şerit OpenCV penceresi açılır'),
        DeclareLaunchArgument('npu_host', default_value='',
                              description='Host Mac/PC NPU offload sunucu IP (ör. 192.168.83.1); boşsa yerel CPU'),
        DeclareLaunchArgument('npu_port', default_value='5555',
                              description='Host NPU offload sunucu TCP portu'),
        # Görev/harita dosyaları: 'auto' world argümanına göre seçilir (saha_dunyasi <-> benim_dunyam)
        DeclareLaunchArgument('mission_file',
                              default_value='auto',
                              description='mission_planning görev GeoJSON yolu (auto: world ile uyumlu)'),
        DeclareLaunchArgument('centerlines_file',
                              default_value='auto',
                              description='mission_planning yol ağı GeoJSON yolu (auto: world ile uyumlu)'),
        DeclareLaunchArgument('world', default_value='benim_dunyam.sdf',
                              description='worlds/ altındaki dünya dosyası (ör. saha_dunyasi.sdf)'),
        DeclareLaunchArgument('localization', default_value='final_odom',
                              description="final_odom: GPS+IMU+odom füzyon node'u | "
                                          "ekf: robot_localization+KISS-ICP"),
        # Spawn pozu ('auto': world argümanına göre benim_dunyam veya saha_dunyasi start pozu)
        DeclareLaunchArgument('spawn_x', default_value='auto'),
        DeclareLaunchArgument('spawn_y', default_value='auto'),
        DeclareLaunchArgument('spawn_z', default_value='auto'),
        DeclareLaunchArgument('spawn_yaw', default_value='auto'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', gz_resource_path),
        SetEnvironmentVariable('LD_LIBRARY_PATH', ld_library_path),
        SetEnvironmentVariable('OMP_NUM_THREADS', '2', condition=use_low_spec),
        SetEnvironmentVariable('OPENBLAS_NUM_THREADS', '2', condition=use_low_spec),
        SetEnvironmentVariable('MKL_NUM_THREADS', '2', condition=use_low_spec),

        # Gazebo (orjinal ros_gz_sim launch'ı)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'])
            ]),
            launch_arguments={
                'gz_args': ['-r --render-engine ', render_engine, ' ', PythonExpression(
                    ["'-s ' if '", headless, "'.lower() == 'true' else ''"]),
                    world_path],
                'on_exit_shutdown': 'True',
            }.items(),
        ),

        # LiDAR ön-işleme + KISS-ICP odometrisi (/kiss/odometry) — sadece EKF hattında gerekli
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory('araba'), 'launch', 'lidarfilters.launch.py')
            ),
            condition=use_ekf,
        ),

        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': robot_description, 'use_sim_time': True}]),

        Node(package='rviz2', executable='rviz2', output='screen', condition=use_rviz,
             arguments=['-d', rviz_config], parameters=[{'use_sim_time': True}]),

        spawn_and_post_stack,
    ])
