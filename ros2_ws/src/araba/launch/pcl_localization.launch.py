import math
import os

import launch
import launch.actions
import launch.events
import launch_ros
import launch_ros.actions
import launch_ros.events
import lifecycle_msgs.msg
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode
from launch_ros.parameter_descriptions import ParameterValue


def _make_pcl_nodes(context):
    pkg_share = get_package_share_directory('araba')
    map_file = LaunchConfiguration('map_file').perform(context)
    if not map_file:
        map_file = os.path.join(pkg_share, 'maps', 'benim_dunyam.pcd')

    yaw = float(LaunchConfiguration('spawn_yaw').perform(context))
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    use_odom = ParameterValue(LaunchConfiguration('use_odom'), value_type=bool)
    use_imu = ParameterValue(LaunchConfiguration('use_imu'), value_type=bool)

    pcl_node = LifecycleNode(
        package='pcl_localization_ros2',
        executable='pcl_localization_node',
        name='pcl_localization',
        namespace='',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'map_path': map_file,
            'global_frame_id': 'map',
            'odom_frame_id': 'odom',
            'base_frame_id': 'base_link',
            'use_pcd_map': True,
            'registration_method': 'NDT',
            'ndt_resolution': 1.0,
            'ndt_step_size': 0.1,
            'transform_epsilon': 0.01,
            'voxel_leaf_size': 0.2,
            'set_initial_pose': True,
            'initial_pose_x': float(LaunchConfiguration('spawn_x').perform(context)),
            'initial_pose_y': float(LaunchConfiguration('spawn_y').perform(context)),
            'initial_pose_z': float(LaunchConfiguration('spawn_z').perform(context)),
            'initial_pose_qx': 0.0,
            'initial_pose_qy': 0.0,
            'initial_pose_qz': qz,
            'initial_pose_qw': qw,
            'use_odom': use_odom,
            'use_imu': use_imu,
        }],
        remappings=[
            ('cloud', LaunchConfiguration('cloud_topic')),
            ('odom', LaunchConfiguration('odom_topic')),
            ('imu', LaunchConfiguration('imu_topic')),
        ],
    )

    to_inactive = launch.actions.EmitEvent(
        event=launch_ros.events.lifecycle.ChangeState(
            lifecycle_node_matcher=launch.events.matches_action(pcl_node),
            transition_id=lifecycle_msgs.msg.Transition.TRANSITION_CONFIGURE,
        )
    )
    from_unconfigured_to_inactive = launch.actions.RegisterEventHandler(
        launch_ros.event_handlers.OnStateTransition(
            target_lifecycle_node=pcl_node,
            goal_state='unconfigured',
            entities=[
                launch.actions.EmitEvent(
                    event=launch_ros.events.lifecycle.ChangeState(
                        lifecycle_node_matcher=launch.events.matches_action(pcl_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_CONFIGURE,
                    )
                ),
            ],
        )
    )
    from_inactive_to_active = launch.actions.RegisterEventHandler(
        launch_ros.event_handlers.OnStateTransition(
            target_lifecycle_node=pcl_node,
            start_state='configuring',
            goal_state='inactive',
            entities=[
                launch.actions.EmitEvent(
                    event=launch_ros.events.lifecycle.ChangeState(
                        lifecycle_node_matcher=launch.events.matches_action(pcl_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_ACTIVATE,
                    )
                ),
            ],
        )
    )

    return [
        pcl_node,
        from_unconfigured_to_inactive,
        from_inactive_to_active,
        to_inactive,
    ]


def generate_launch_description():
    default_map = os.path.join(
        get_package_share_directory('araba'), 'maps', 'benim_dunyam.pcd'
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('map_file', default_value=default_map,
                              description='NDT eşleştirme için PCD harita yolu'),
        DeclareLaunchArgument('cloud_topic', default_value='/deos/sensors/lidar/points_downsampled'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('imu_topic', default_value='/imu/data'),
        DeclareLaunchArgument('use_odom', default_value='false'),
        DeclareLaunchArgument('use_imu', default_value='false'),
        DeclareLaunchArgument('spawn_x', default_value='45.31'),
        DeclareLaunchArgument('spawn_y', default_value='16.0'),
        DeclareLaunchArgument('spawn_z', default_value='0.26'),
        DeclareLaunchArgument('spawn_yaw', default_value='1.58'),
        OpaqueFunction(function=_make_pcl_nodes),
    ])
