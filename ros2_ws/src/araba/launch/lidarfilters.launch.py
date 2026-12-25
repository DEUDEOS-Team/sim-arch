from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description='Simülasyon saati (/clock) kullanılsın mı'),

        # 1. KATMAN: Voxel Grid Seyreltme (yüksek frekanslı 33k noktalı bulutu ~15x küçültür)
        # Not: ROS 2 Jazzy filter_voxel_grid_node input/output_frame dönüşümü yapmaz;
        # z kırpması aşağıda filter_crop_box_node ile base_link çerçevesinde uygulanır.
        Node(
            package='pcl_ros',
            executable='filter_voxel_grid_node',
            name='voxel_grid_filter',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'filter_field_name': 'z',
                'filter_limit_min': -5.0,
                'filter_limit_max': 5.0,
                'filter_limit_negative': False,
                'leaf_size': 0.2,
            }],
            remappings=[
                ('input', '/lidar/scan/points'),
                ('output', '/lidar/scan/points_voxel'),
            ],
        ),

        # 2. KATMAN: TF -> base_link dönüşümü ve yükseklik filtresi (-0.5..2.0 m)
        # URDF robot_state_publisher'ın lidar_sensor_link -> base_link TF'ini kullanır;
        # böylece yerden <0.85 m koniler sensör çerçevesinde kırpılmaz.
        Node(
            package='pcl_ros',
            executable='filter_crop_box_node',
            name='base_link_crop_filter',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'input_frame': 'lidar_sensor_link',
                'output_frame': 'base_link',
                'min_x': -100.0,
                'max_x': 100.0,
                'min_y': -100.0,
                'max_y': 100.0,
                'min_z': -0.5,
                'max_z': 2.0,
                'negative': False,
            }],
            remappings=[
                ('input', '/lidar/scan/points_voxel'),
                ('output', '/deos/sensors/lidar/points_downsampled'),
            ],
        ),

        # 3. KATMAN: KISS-ICP Odometrisi (nokta bulutu artık gerçek base_link çerçevesinde)
        Node(
            package='kiss_icp',
            executable='kiss_icp_node',
            name='kiss_icp_node',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'lidar_odom_frame': 'odom',
                'base_frame': 'base_link',
                'publish_odom_tf': False,
            }],
            remappings=[
                ('pointcloud_topic', '/deos/sensors/lidar/points_downsampled'),
                ('odometry', '/kiss/odometry'),
            ],
        ),
    ])
